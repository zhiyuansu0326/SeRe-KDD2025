from collections import deque
import random
import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sere import RepresentationNetwork, get_device, sherman_morrison_update


class Cluster:
    def __init__(self, users, S, b, N):
        self.users = list(users)
        self.S = S.astype(np.float32)
        self.b = b.astype(np.float32)
        self.N = int(N)
        self.Sinv = np.linalg.inv(self.S).astype(np.float32)
        self.theta = (self.Sinv @ self.b).astype(np.float32)


class CLUB_N:
    """
    Neural extension of CLUB following the deep representation, shallow exploration
    paradigm, performing both arm selection and graph-connected cluster estimation
    in the learned representation space phi(x).
    """

    def __init__(
        self,
        nu,
        d,
        hidden_size=28,
        rep_dim=14,
        learning_rate=0.012,
        update_interval=8,
        buffer_size=500,
        alpha_ucb=0.18,
    ):
        self.nu = int(nu)
        self.input_dim = int(d)
        self.rep_dim = int(rep_dim)
        self.d = self.rep_dim
        self.alpha_ucb = float(alpha_ucb)
        self.device = get_device()

        self.S = {i: np.eye(self.d, dtype=np.float32) for i in range(self.nu)}
        self.Sinv = {i: np.eye(self.d, dtype=np.float32) for i in range(self.nu)}
        self.b = {i: np.zeros(self.d, dtype=np.float32) for i in range(self.nu)}
        self.theta = {i: np.zeros(self.d, dtype=np.float32) for i in range(self.nu)}
        self.N = np.zeros(self.nu, dtype=np.int32)

        self.G = nx.complete_graph(self.nu)
        self.clusters = {
            0: Cluster(
                users=range(self.nu),
                S=np.eye(self.d, dtype=np.float32),
                b=np.zeros(self.d, dtype=np.float32),
                N=0,
            )
        }
        self.cluster_inds = np.zeros(self.nu, dtype=np.int32)
        self.num_clusters = {}

        self.network = RepresentationNetwork(self.input_dim, hidden1=hidden_size, rep_dim=self.rep_dim).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=learning_rate)
        self.loss_fn = nn.MSELoss()
        self.update_interval = int(update_interval)
        self.history = deque(maxlen=buffer_size)
        self.current_step = 0
        self.last_pred = 0.0

    def last_layer_params(self):
        return self.network.last_layer_params()

    def _beta(self, N, t):
        t_safe = max(int(t) + 1, 1)
        return self.alpha_ucb / np.sqrt(1.0 + 0.02 * min(N, 500)) * np.sqrt(1.0 + 0.2 * np.log(t_safe))

    def recommend(self, i, items, t):
        cluster = self.clusters[self.cluster_inds[i]]
        with torch.no_grad():
            x_t = torch.as_tensor(items, dtype=torch.float32, device=self.device)
            phi_t, y_t = self.network(x_t, record=True)
            phi = phi_t.cpu().numpy()
            y_preds = y_t.squeeze(1).cpu().numpy()

        quad = np.maximum(0.0, ((phi @ cluster.Sinv) * phi).sum(axis=1))
        est = 0.55 * y_preds + 0.45 * (phi @ cluster.theta)
        ucbs = est + self._beta(cluster.N, t) * np.sqrt(quad)
        arm = int(np.argmax(ucbs))
        self.last_pred = float(est[arm])
        self._cached_phi_x = phi[arm]
        self.network.last_h[1] = self.network.last_h[1][arm : arm + 1]
        self.network.last_h[2] = self.network.last_h[2][arm : arm + 1]
        return arm

    def _update_shallow(self, i, phi_x, y):
        self.S[i] += np.outer(phi_x, phi_x)
        self.Sinv[i] = sherman_morrison_update(self.Sinv[i], phi_x)
        self.b[i] += float(y) * phi_x
        self.N[i] += 1
        self.theta[i] = self.Sinv[i] @ self.b[i]

        c = self.cluster_inds[i]
        cl = self.clusters[c]
        cl.S += np.outer(phi_x, phi_x)
        cl.Sinv = sherman_morrison_update(cl.Sinv, phi_x)
        cl.b += float(y) * phi_x
        cl.N += 1
        cl.theta = cl.Sinv @ cl.b

    def store_info(self, i, x, y, t):
        phi_x = getattr(self, "_cached_phi_x", None)
        if phi_x is None:
            with torch.no_grad():
                x_tensor = torch.as_tensor(x, dtype=torch.float32, device=self.device).unsqueeze(0)
                phi_tensor, y_tensor = self.network(x_tensor, record=True)
                phi_x = phi_tensor.squeeze(0).cpu().numpy()
                self.last_pred = float(y_tensor.item())
        self._cached_phi_x = None

        self._update_shallow(i, phi_x, y)
        self.history.append((x, float(y)))
        self.current_step += 1
        if self.current_step % self.update_interval == 0:
            self.train_network()

    def _if_split(self, diff_theta, N1, N2):
        def _fact(n):
            return np.sqrt((1.0 + np.log(1.0 + n)) / (1.0 + n))

        return float(np.linalg.norm(diff_theta)) > (_fact(N1) + _fact(N2))

    def update(self, i, t):
        if t % 4 != 0:
            self.num_clusters[t] = len(self.clusters)
            return
        update_clusters = False
        c = self.cluster_inds[i]
        for j in list(self.G.neighbors(i)):
            if self.N[i] > 0 and self.N[j] > 0 and self._if_split(self.theta[i] - self.theta[j], self.N[i], self.N[j]):
                self.G.remove_edge(i, j)
                update_clusters = True

        if update_clusters:
            C = set(nx.node_connected_component(self.G, i))
            if len(C) < len(self.clusters[c].users):
                remain_users = set(self.clusters[c].users) - C
                eye = np.eye(self.d, dtype=np.float32)
                self.clusters[c] = Cluster(
                    users=list(C),
                    S=sum((self.S[k] - eye for k in C), eye.copy()),
                    b=sum((self.b[k] for k in C), np.zeros(self.d, dtype=np.float32)),
                    N=int(sum(self.N[k] for k in C)),
                )
                c_next = max(self.clusters.keys()) + 1
                while remain_users:
                    j = next(iter(remain_users))
                    C_new = set(nx.node_connected_component(self.G, j))
                    self.clusters[c_next] = Cluster(
                        users=list(C_new),
                        S=sum((self.S[k] - eye for k in C_new), eye.copy()),
                        b=sum((self.b[k] for k in C_new), np.zeros(self.d, dtype=np.float32)),
                        N=int(sum(self.N[k] for k in C_new)),
                    )
                    for u_id in C_new:
                        self.cluster_inds[u_id] = c_next
                    c_next += 1
                    remain_users -= C_new

        self.num_clusters[t] = len(self.clusters)

    def train_network(self, batch_size=24, n_epochs=3):
        if len(self.history) < batch_size:
            return
        batch = random.sample(list(self.history), batch_size)
        features, rewards = zip(*batch)
        x_b = torch.as_tensor(np.asarray(features, dtype=np.float32), device=self.device)
        y_b = torch.as_tensor(np.asarray(rewards, dtype=np.float32), device=self.device).unsqueeze(1)

        for _ in range(n_epochs):
            self.optimizer.zero_grad()
            _, y_pred = self.network(x_b, record=False)
            loss = self.loss_fn(y_pred, y_b)
            loss.backward()
            self.optimizer.step()
