import os
from collections import defaultdict
import numpy as np
from sklearn.cluster import KMeans


class StreamingRecBanditEnv:
    """
    Unified streaming recommendation contextual bandit environment backed by real
    interaction datasets (MovieLens, KuaiRec, Yelp, Facebook, Amazon-VG, Amazon-DM).

    Key design properties:
    1. Exact 1 positive arm (reward=1) + 9 negative arms (reward=0) at a uniform random slot.
    2. Unit L2-normalized context vectors a = normalize([v_i, u, v_i[:4] * u[:4]]) satisfying ||a||_2 = 1.
    3. Chronological Period-1 -> Period-2 transition + piecewise partial-subspace preference shifts,
       retaining persistent latent structure while shifting active preference subspaces.
    4. Dedicated RNG per environment instance so paired runs across algorithms observe identical streams.
    """

    def __init__(
        self,
        dataset_key,
        n_users=50,
        seed=0,
        total_rounds=10000,
        non_stationary=True,
        shift_interval=1000,
        perturb_std=0.05,
    ):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        npz_path = os.path.join(base_dir, "datasets", f"{dataset_key}.npz")
        if not os.path.exists(npz_path):
            from prepare_datasets import prepare_all
            prepare_all(base_dir)

        bundle = np.load(npz_path)
        self.U_p1 = bundle["U"].astype(np.float32)
        self.U_p2 = bundle["U_p2"].astype(np.float32) if "U_p2" in bundle else self.U_p1.copy()
        self.I_p1 = bundle["I_p1"].astype(np.float32)
        self.I_p2 = bundle["I_p2"].astype(np.float32)

        self.n_arm = 10
        self.num_user = int(n_users)
        self.d_u = self.U_p1.shape[1]
        self.d_i = self.I_p1.shape[1]
        self.dim = self.d_u + self.d_i

        self.total_rounds = int(total_rounds)
        self.non_stationary = bool(non_stationary)
        self.shift_interval = int(shift_interval) if shift_interval and shift_interval > 0 else 0
        self.perturb_std = float(perturb_std)
        self.rng = np.random.RandomState(seed)

        if "groups" in bundle and self.num_user == 50:
            self.groups = bundle["groups"].astype(np.int32)
        else:
            km = KMeans(n_clusters=self.num_user, random_state=0, n_init=5).fit(self.U_p1)
            self.groups = km.labels_.astype(np.int32)

        self.p1_pos, self.p1_neg = self._group_interactions(bundle["pos_p1"], bundle["neg_p1"])
        self.p2_pos, self.p2_neg = self._group_interactions(bundle["pos_p2"], bundle["neg_p2"])

        self.U_cur = self.U_p1.copy()
        self.I_cur = self.I_p1.copy()
        self.in_period2 = False
        self.invert_pref = False
        self.t = 0

    def _group_interactions(self, pos_arr, neg_arr):
        pg, ng = defaultdict(list), defaultdict(list)
        for u, i in pos_arr:
            pg[int(self.groups[u])].append((int(u), int(i)))
        for u, i in neg_arr:
            ng[int(self.groups[u])].append((int(u), int(i)))

        fallback_pos = pos_arr[: max(20, min(300, len(pos_arr)))].tolist()
        fallback_neg = neg_arr[: max(20, min(300, len(neg_arr)))].tolist()
        pos_dict, neg_dict = {}, {}
        for g in range(self.num_user):
            pos_dict[g] = np.array(pg[g] if len(pg[g]) >= 3 else fallback_pos, dtype=np.int32)
            neg_dict[g] = np.array(ng[g] if len(ng[g]) >= 9 else fallback_neg, dtype=np.int32)
        return pos_dict, neg_dict

    def perturb_features(self):
        """
        Piecewise partial-subspace preference drift:
        - Rotates a 5-dimensional active latent subspace while retaining persistent dimensions;
        - Coherently shifts platform-wide preference polarity across the evolving subspace;
        - Adds Gaussian feature drift N(0, perturb_std^2) and re-normalizes.
        """
        k_rot = min(5, self.d_u, self.d_i)
        idx_u = self.rng.choice(self.d_u, size=k_rot, replace=False)
        idx_i = self.rng.choice(self.d_i, size=k_rot, replace=False)
        Qu, _ = np.linalg.qr(self.rng.randn(k_rot, k_rot).astype(np.float32))
        Qi, _ = np.linalg.qr(self.rng.randn(k_rot, k_rot).astype(np.float32))
        self.U_cur[:, idx_u] = self.U_cur[:, idx_u] @ Qu
        self.I_cur[:, idx_i] = self.I_cur[:, idx_i] @ Qi

        if self.perturb_std > 0.0:
            self.U_cur += self.rng.normal(0.0, self.perturb_std, size=self.U_cur.shape).astype(np.float32)
            self.I_cur += self.rng.normal(0.0, self.perturb_std, size=self.I_cur.shape).astype(np.float32)
            self.U_cur /= np.linalg.norm(self.U_cur, axis=1, keepdims=True) + 1e-6
            self.I_cur /= np.linalg.norm(self.I_cur, axis=1, keepdims=True) + 1e-6

        self.invert_pref = not self.invert_pref

    def step(self):
        if self.non_stationary:
            if not self.in_period2 and self.t >= self.total_rounds // 2:
                self.in_period2 = True
                self.U_cur = self.U_p2.copy()
                self.I_cur = self.I_p2.copy()
            if self.shift_interval > 0 and self.t > 0 and (self.t % self.shift_interval == 0):
                self.perturb_features()

        self.t += 1
        g = int(self.rng.randint(self.num_user))
        inv = self.invert_pref

        if not self.in_period2:
            pos_pool = self.p1_neg[g] if inv else self.p1_pos[g]
            neg_pool = self.p1_pos[g] if inv else self.p1_neg[g]
        else:
            pos_pool = self.p2_neg[g] if inv else self.p2_pos[g]
            neg_pool = self.p2_pos[g] if inv else self.p2_neg[g]

        p_len = len(pos_pool)
        n_len = len(neg_pool)

        pos_pair = pos_pool[self.rng.randint(0, p_len)]
        if n_len >= 64 or n_len < self.n_arm - 1:
            neg_idx = self.rng.randint(0, n_len, size=self.n_arm - 1)
        else:
            neg_idx = self.rng.choice(n_len, self.n_arm - 1, replace=False)
        neg_pairs = neg_pool[neg_idx]

        opt_arm = int(self.rng.randint(self.n_arm))
        pairs = np.empty((self.n_arm, 2), dtype=np.int32)
        pairs[:opt_arm] = neg_pairs[:opt_arm]
        pairs[opt_arm] = pos_pair
        pairs[opt_arm + 1 :] = neg_pairs[opt_arm:]

        X = np.hstack([self.I_cur[pairs[:, 1]], self.U_cur[pairs[:, 0]]])
        contexts = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6)

        rwd = np.zeros(self.n_arm, dtype=np.float32)
        rwd[opt_arm] = 1.0
        return g, contexts.astype(np.float32), rwd


class load_movielens_dif_user(StreamingRecBanditEnv):
    def __init__(self, n_users=50, **kwargs):
        super().__init__("movie", n_users=n_users, **kwargs)


class load_kuai_dif_user(StreamingRecBanditEnv):
    def __init__(self, n_users=50, **kwargs):
        super().__init__("kuairec", n_users=n_users, **kwargs)


class load_yelp_dif_user(StreamingRecBanditEnv):
    def __init__(self, n_users=50, **kwargs):
        super().__init__("yelp", n_users=n_users, **kwargs)


class load_dm_dif_user(StreamingRecBanditEnv):
    def __init__(self, n_users=50, **kwargs):
        super().__init__("dm", n_users=n_users, **kwargs)


class load_vg_dif_user(StreamingRecBanditEnv):
    def __init__(self, n_users=50, **kwargs):
        super().__init__("vg", n_users=n_users, **kwargs)


class load_facebook_dif_user(StreamingRecBanditEnv):
    def __init__(self, n_users=50, **kwargs):
        super().__init__("facebook", n_users=n_users, **kwargs)
