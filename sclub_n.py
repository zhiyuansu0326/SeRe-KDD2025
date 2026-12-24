from collections import deque
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sclub import Cluster
from sere import RepresentationNetwork, get_device, sherman_morrison_update


class SCLUB_N:
    """
    Neural extension of SCLUB using deep representation + shallow split-and-merge
    cluster exploration in the learned representation space phi(x).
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

        self.clusters = {
            0: Cluster(
                users=list(range(self.nu)),
                S=np.eye(self.d, dtype=np.float32),
                b=np.zeros(self.d, dtype=np.float32),
                N=0,
                checks={i: False for i in range(self.nu)},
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

    def last_layer_params(self):
        return self.network.last_layer_params()

    @staticmethod
    def _is_power2(n):
        return n > 0 and ((n & (n - 1)) == 0)

    def _init_each_stage(self):
        for c in self.clusters:
            self.clusters[c].checks = {i: False for i in self.clusters[c].users}
            self.clusters[c].checked = False

    def _beta(self, N, t):
        t_safe = max(int(t) + 1, 1)
        return self.alpha_ucb / np.sqrt(1.0 + 0.02 * min(N, 500)) * np.sqrt(1.0 + 0.2 * np.log(t_safe))

    def recommend(self, i, items, t):
        if self._is_power2(t):
            self._init_each_stage()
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

    def store_info(self, i, x, y, t, r=None, br=1.0):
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
        if self.current_step % self.update_interval == 0:
            self.train_network()

    @staticmethod
    def _factT(T):
        return np.sqrt((1.0 + np.log(1.0 + T)) / (1.0 + T))

    def _split_or_merge(self, theta_diff, N1, N2, split=True):
        thresh = self._factT(N1) + self._factT(N2)
        norm_val = float(np.linalg.norm(theta_diff))
        return norm_val > thresh if split else norm_val < 0.5 * thresh

    def _cluster_avg_freq(self, c, t):
        return self.clusters[c].N / max(len(self.clusters[c].users) * t, 1)

    def _split_or_merge_p(self, p1, p2, t, split=True):
        thresh = np.sqrt(2.0) * self._factT(t)
        diff = abs(p1 - p2)
        return diff > thresh if split else diff < 0.5 * thresh

    def split(self, i, t):
        c = self.cluster_inds[i]
        cluster = self.clusters[c]
        cluster.update_check(i)

        if len(cluster.users) > 1 and (
            self._split_or_merge_p(self.N[i] / (t + 1), self._cluster_avg_freq(c, t + 1), t + 1, split=True)
            or self._split_or_merge(self.theta[i] - cluster.theta, self.N[i], cluster.N, split=True)
        ):
            cmax = max(self.clusters.keys())
            cnew = next((k for k in range(cmax + 2) if k not in self.clusters), cmax + 1)
            self.clusters[cnew] = Cluster(
                users=[i],
                S=self.S[i].copy(),
                b=self.b[i].copy(),
                N=int(self.N[i]),
                checks={i: True},
            )
            self.cluster_inds[i] = cnew

            eye = np.eye(self.d, dtype=np.float32)
            cluster.users.remove(i)
            cluster.S = cluster.S - self.S[i] + eye
            cluster.b = cluster.b - self.b[i]
            cluster.N = max(0, cluster.N - int(self.N[i]))
            cluster.Sinv = np.linalg.inv(cluster.S).astype(np.float32)
            cluster.theta = cluster.Sinv @ cluster.b
            cluster.checks.pop(i, None)
            cluster.checked = len(cluster.users) == sum(cluster.checks.values())

    def merge(self, t):
        if t % 10 != 0:
            self.num_clusters[t] = len(self.clusters)
            return
        c_keys = sorted(list(self.clusters.keys()))
        eye = np.eye(self.d, dtype=np.float32)
        for idx1, c1 in enumerate(c_keys):
            if c1 not in self.clusters or not self.clusters[c1].checked:
                continue
            for c2 in c_keys[idx1 + 1 :]:
                if c2 not in self.clusters or not self.clusters[c2].checked:
                    continue
                if self._split_or_merge(
                    self.clusters[c1].theta - self.clusters[c2].theta,
                    self.clusters[c1].N,
                    self.clusters[c2].N,
                    split=False,
                ) and self._split_or_merge_p(
                    self._cluster_avg_freq(c1, t + 1),
                    self._cluster_avg_freq(c2, t + 1),
                    t + 1,
                    split=False,
                ):
                    for u_id in self.clusters[c2].users:
                        self.cluster_inds[u_id] = c1
                    self.clusters[c1].users.extend(self.clusters[c2].users)
                    self.clusters[c1].S = self.clusters[c1].S + self.clusters[c2].S - eye
                    self.clusters[c1].b = self.clusters[c1].b + self.clusters[c2].b
                    self.clusters[c1].N = self.clusters[c1].N + self.clusters[c2].N
                    self.clusters[c1].Sinv = np.linalg.inv(self.clusters[c1].S).astype(np.float32)
                    self.clusters[c1].theta = self.clusters[c1].Sinv @ self.clusters[c1].b
                    self.clusters[c1].checks.update(self.clusters[c2].checks)
                    self.clusters[c1].checked = len(self.clusters[c1].users) == sum(self.clusters[c1].checks.values())
                    del self.clusters[c2]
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
