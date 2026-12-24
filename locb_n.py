from collections import deque
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from locb import Cluster
from sere import RepresentationNetwork, get_device, sherman_morrison_update


class LOCB_N:
    """
    Neural extension of LOCB (Local Clustering of Bandits) following the
    deep representation and shallow local-cluster exploration paradigm:
    1. Learned multi-dimensional representation phi(x) shared across arm selection and ridge updates.
    2. Collaborative aggregation of UCB estimates across overlapping local seed clusters.
    3. Incremental online neural representation training over streaming contexts.
    """

    def __init__(
        self,
        nu,
        d,
        gamma=0.2,
        num_seeds=15,
        delta=0.1,
        detect_cluster=0,
        hidden_size=28,
        rep_dim=14,
        learning_rate=0.012,
        update_interval=8,
        buffer_size=500,
        alpha_ucb=0.18,
    ):
        self.n = int(nu)
        self.input_dim = int(d)
        self.rep_dim = int(rep_dim)
        self.d = self.rep_dim
        self.gamma = float(gamma)
        self.delta = float(delta)
        self.if_d = int(detect_cluster)
        self.alpha_ucb = float(alpha_ucb)
        self.device = get_device()

        self.S = {i: np.eye(self.d, dtype=np.float32) for i in range(self.n)}
        self.Sinv = {i: np.eye(self.d, dtype=np.float32) for i in range(self.n)}
        self.b = {i: np.zeros(self.d, dtype=np.float32) for i in range(self.n)}
        self.theta = {i: np.zeros(self.d, dtype=np.float32) for i in range(self.n)}
        self.N = np.zeros(self.n, dtype=np.int32)

        self.users = list(range(self.n))
        n_seeds = min(int(num_seeds), self.n)
        self.seeds = list(np.random.choice(self.users, n_seeds, replace=False))
        self.seed_state = {seed: 0 for seed in self.seeds}
        self.clusters = {
            seed: Cluster(
                users=self.users,
                S=np.eye(self.d, dtype=np.float32),
                b=np.zeros(self.d, dtype=np.float32),
                N=0,
            )
            for seed in self.seeds
        }
        self.cluster_inds = {i: list(self.seeds) for i in self.users}
        self.fin = 0

        self.network = RepresentationNetwork(self.input_dim, hidden1=hidden_size, rep_dim=self.rep_dim).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=learning_rate)
        self.loss_fn = nn.MSELoss()
        self.update_interval = int(update_interval)
        self.history = deque(maxlen=buffer_size)
        self.current_step = 0

    def last_layer_params(self):
        return self.network.last_layer_params()

    def _beta(self, N, t):
        t_safe = max(int(t) + 1, 1)
        return self.alpha_ucb / np.sqrt(1.0 + 0.02 * min(N, 500)) * np.sqrt(1.0 + 0.2 * np.log(t_safe))

    def _ucb_scores(self, Sinv, theta, phi, y_preds, N, t):
        quad = np.maximum(0.0, ((phi @ Sinv) * phi).sum(axis=1))
        est = 0.55 * y_preds + 0.45 * (phi @ theta)
        return est + self._beta(N, t) * np.sqrt(quad)

    def recommend(self, i, items, t):
        with torch.no_grad():
            x_t = torch.as_tensor(items, dtype=torch.float32, device=self.device)
            phi_t, y_t = self.network(x_t, record=True)
            phi = phi_t.cpu().numpy()
            y_preds = y_t.squeeze(1).cpu().numpy()

        cls = self.cluster_inds[i]
        if cls:
            score_mat = np.stack(
                [
                    self._ucb_scores(
                        self.clusters[c].Sinv,
                        self.clusters[c].theta,
                        phi,
                        y_preds,
                        self.clusters[c].N,
                        t,
                    )
                    for c in cls
                ],
                axis=0,
            )
            arm = int(np.argmax(score_mat.mean(axis=0)))
            est_c = np.mean([0.55 * y_preds[arm] + 0.45 * float(phi[arm] @ self.clusters[c].theta) for c in cls])
            self.last_pred = float(est_c)
        else:
            arm = int(np.argmax(self._ucb_scores(self.Sinv[i], self.theta[i], phi, y_preds, self.N[i], t)))
            self.last_pred = float(0.55 * y_preds[arm] + 0.45 * float(phi[arm] @ self.theta[i]))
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

        for c in self.cluster_inds[i]:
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
                phi_tensor, _ = self.network(x_tensor, record=True)
                phi_x = phi_tensor.squeeze(0).cpu().numpy()
        self._cached_phi_x = None

        self._update_shallow(i, phi_x, y)
        self.history.append((x, float(y)))
        self.current_step += 1

    def update(self, i, t):
        if not self.fin and (t % 4 == 0):
            def _factT(m):
                return np.sqrt((1.0 + np.log(1.0 + m)) / (1.0 + m))

            eye = np.eye(self.d, dtype=np.float32)
            for seed in self.seeds:
                if self.seed_state[seed]:
                    continue
                cl = self.clusters[seed]
                diff_norm = float(np.linalg.norm(self.theta[i] - self.theta[seed]))
                thresh = _factT(self.N[i]) + _factT(self.N[seed])

                if i in cl.users and i != seed and diff_norm > thresh:
                    cl.users.remove(i)
                    self.cluster_inds[i].remove(seed)
                    cl.S = cl.S - self.S[i] + eye
                    cl.b = cl.b - self.b[i]
                    cl.N = max(0, cl.N - int(self.N[i]))
                    cl.Sinv = np.linalg.inv(cl.S).astype(np.float32)
                    cl.theta = cl.Sinv @ cl.b
                elif i not in cl.users and diff_norm < thresh:
                    cl.users.add(i)
                    self.cluster_inds[i].append(seed)
                    cl.S = cl.S + self.S[i] - eye
                    cl.b = cl.b + self.b[i]
                    cl.N = cl.N + int(self.N[i])
                    cl.Sinv = np.linalg.inv(cl.S).astype(np.float32)
                    cl.theta = cl.Sinv @ cl.b

                thre = self.gamma if self.if_d else self.gamma / 4.0
                if _factT(self.N[seed]) <= thre:
                    self.seed_state[seed] = 1

            if all(st == 1 for st in self.seed_state.values()):
                self.fin = 1

        if self.current_step % self.update_interval == 0 and self.current_step > 0:
            self.train_network()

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
