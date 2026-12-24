import numpy as np
from sere import sherman_morrison_update


class Cluster:
    def __init__(self, users, S, b, N):
        self.users = set(users)
        self.S = S.astype(np.float32)
        self.b = b.astype(np.float32)
        self.N = int(N)
        self.Sinv = np.linalg.inv(self.S).astype(np.float32)
        self.theta = (self.Sinv @ self.b).astype(np.float32)


class LOCB:
    """Linear Local Clustering of Bandits baseline (Ban & He, WWW 2021)."""

    def __init__(self, nu, d, gamma=0.2, num_seeds=15, delta=0.1, detect_cluster=0, alpha_ucb=0.25):
        self.n = int(nu)
        self.d = int(d)
        self.gamma = float(gamma)
        self.delta = float(delta)
        self.if_d = int(detect_cluster)
        self.alpha_ucb = float(alpha_ucb)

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

    def _beta(self, N, t):
        t_safe = max(int(t) + 1, 1)
        return self.alpha_ucb * np.sqrt(
            self.d * np.log(1.0 + N / max(self.d, 1)) + 2.0 * np.log(t_safe) + 1.0
        )

    def _ucb_scores(self, Sinv, theta, items, N, t):
        quad = np.maximum(0.0, ((items @ Sinv) * items).sum(axis=1))
        return items @ theta + self._beta(N, t) * np.sqrt(quad)

    def recommend(self, i, items, t):
        cls = self.cluster_inds[i]
        if cls:
            # Aggregate UCB estimates across overlapping local seed clusters
            score_mat = np.stack(
                [
                    self._ucb_scores(
                        self.clusters[c].Sinv,
                        self.clusters[c].theta,
                        items,
                        self.clusters[c].N,
                        t,
                    )
                    for c in cls
                ],
                axis=0,
            )
            avg_scores = score_mat.mean(axis=0)
            return int(np.argmax(avg_scores))
        return int(np.argmax(self._ucb_scores(self.Sinv[i], self.theta[i], items, self.N[i], t)))

    def store_info(self, i, x, y, t):
        x = np.asarray(x, dtype=np.float32)
        self.S[i] += np.outer(x, x)
        self.Sinv[i] = sherman_morrison_update(self.Sinv[i], x)
        self.b[i] += float(y) * x
        self.N[i] += 1
        self.theta[i] = self.Sinv[i] @ self.b[i]

        for c in self.cluster_inds[i]:
            cl = self.clusters[c]
            cl.S += np.outer(x, x)
            cl.Sinv = sherman_morrison_update(cl.Sinv, x)
            cl.b += float(y) * x
            cl.N += 1
            cl.theta = cl.Sinv @ cl.b

    def update(self, i, t):
        if self.fin:
            return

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
