import networkx as nx
import numpy as np
from sere import sherman_morrison_update


class Cluster:
    def __init__(self, users, S, b, N):
        self.users = list(users)
        self.S = S.astype(np.float32)
        self.b = b.astype(np.float32)
        self.N = int(N)
        self.Sinv = np.linalg.inv(self.S).astype(np.float32)
        self.theta = (self.Sinv @ self.b).astype(np.float32)


class CLUB:
    """Linear Clustering of Bandits baseline (Gentile et al., ICML 2014)."""

    def __init__(self, nu, d, alpha_ucb=0.25, alpha_split=1.0):
        self.nu = int(nu)
        self.d = int(d)
        self.alpha_ucb = float(alpha_ucb)
        self.alpha_split = float(alpha_split)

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

    def _beta(self, N, t):
        t_safe = max(int(t) + 1, 1)
        return self.alpha_ucb * np.sqrt(
            self.d * np.log(1.0 + N / max(self.d, 1)) + 2.0 * np.log(t_safe) + 1.0
        )

    def recommend(self, i, items, t):
        cluster = self.clusters[self.cluster_inds[i]]
        quad = np.maximum(0.0, ((items @ cluster.Sinv) * items).sum(axis=1))
        ucbs = items @ cluster.theta + self._beta(cluster.N, t) * np.sqrt(quad)
        return int(np.argmax(ucbs))

    def store_info(self, i, x, y, t):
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

    def _if_split(self, diff_theta, N1, N2):
        def _fact(n):
            return np.sqrt((1.0 + np.log(1.0 + n)) / (1.0 + n))

        return float(np.linalg.norm(diff_theta)) > self.alpha_split * (_fact(N1) + _fact(N2))

    def update(self, i, t):
        update_clusters = False
        c = self.cluster_inds[i]
        neighbors = list(self.G.neighbors(i))
        for j in neighbors:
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
