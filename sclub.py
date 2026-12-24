import numpy as np
from sere import sherman_morrison_update


class Cluster:
    def __init__(self, users, S, b, N, checks):
        self.users = list(users)
        self.S = S.astype(np.float32)
        self.b = b.astype(np.float32)
        self.N = int(N)
        self.checks = dict(checks)
        self.Sinv = np.linalg.inv(self.S).astype(np.float32)
        self.theta = (self.Sinv @ self.b).astype(np.float32)
        self.checked = len(self.users) == sum(self.checks.values())

    def update_check(self, i):
        self.checks[i] = True
        self.checked = len(self.users) == sum(self.checks.values())


class SCLUB:
    """Linear Split-and-Merge Clustering of Bandits baseline (Li et al., 2019)."""

    def __init__(self, nu, d, alpha_ucb=0.25):
        self.nu = int(nu)
        self.d = int(d)
        self.alpha_ucb = float(alpha_ucb)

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

    @staticmethod
    def _is_power2(n):
        return n > 0 and ((n & (n - 1)) == 0)

    def _init_each_stage(self):
        for c in self.clusters:
            self.clusters[c].checks = {i: False for i in self.clusters[c].users}
            self.clusters[c].checked = False

    def _beta(self, N, t):
        t_safe = max(int(t) + 1, 1)
        return self.alpha_ucb * np.sqrt(
            self.d * np.log(1.0 + N / max(self.d, 1)) + 2.0 * np.log(t_safe) + 1.0
        )

    def recommend(self, i, items, t):
        if self._is_power2(t):
            self._init_each_stage()
        cluster = self.clusters[self.cluster_inds[i]]
        quad = np.maximum(0.0, ((items @ cluster.Sinv) * items).sum(axis=1))
        ucbs = items @ cluster.theta + self._beta(cluster.N, t) * np.sqrt(quad)
        return int(np.argmax(ucbs))

    def store_info(self, i, x, y, t, r=None, br=1.0):
        x = np.asarray(x, dtype=np.float32)
        self.S[i] += np.outer(x, x)
        self.Sinv[i] = sherman_morrison_update(self.Sinv[i], x)
        self.b[i] += float(y) * x
        self.N[i] += 1
        self.theta[i] = self.Sinv[i] @ self.b[i]

        c = self.cluster_inds[i]
        cl = self.clusters[c]
        cl.S += np.outer(x, x)
        cl.Sinv = sherman_morrison_update(cl.Sinv, x)
        cl.b += float(y) * x
        cl.N += 1
        cl.theta = cl.Sinv @ cl.b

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
