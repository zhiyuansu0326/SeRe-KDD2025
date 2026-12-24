from collections import deque
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sere import get_device, sherman_morrison_update


class MetaInteractionNetwork(nn.Module):
    """
    Two-hidden-layer ReLU meta network for M-CNB capturing nonlinear user-item
    cross-interactions alongside raw contextual features. Exposes fc1, fc2, fc_out,
    and last_h identically to RepresentationNetwork for model-agnostic SeRe.
    """

    def __init__(self, in_dim, hidden1=32, rep_dim=16):
        super().__init__()
        self.raw_dim = int(in_dim)
        self.half = self.raw_dim // 2
        self.in_dim = self.raw_dim + self.half
        self.hidden1 = int(hidden1)
        self.rep_dim = int(rep_dim)
        self.fc1 = nn.Linear(self.in_dim, self.hidden1)
        self.fc2 = nn.Linear(self.hidden1, self.rep_dim)
        self.fc_out = nn.Linear(self.rep_dim, 1)
        self.activate = nn.ReLU()
        self.last_h = {}

    def forward(self, x, record=False):
        inter = x[:, : self.half] * x[:, self.half : 2 * self.half]
        x_aug = torch.cat([x, 1.5 * inter], dim=-1)
        h1 = self.activate(self.fc1(x_aug))
        h2 = self.activate(self.fc2(h1))
        if record:
            self.last_h[1] = h1.detach()
            self.last_h[2] = h2.detach()
        y_pred = self.fc_out(h2)
        phi = h2 / (torch.norm(h2, dim=-1, keepdim=True) + 1e-6)
        return phi, y_pred

    def last_layer_params(self):
        return torch.cat([p.detach().flatten().clone() for p in self.fc_out.parameters()])


class MCNB:
    """
    Meta Clustering of Neural Bandits (Ban et al., KDD 2024).
    - Forms item-dependent (epsilon_1, epsilon_2)-user clusters dynamically on candidate arms A_t;
    - Collaboratively trains a meta interaction neural network across clustered interactions;
    - Computes cluster-adapted predictions and elliptical NeuralUCB exploration in O(d^2).
    """

    def __init__(
        self,
        dim,
        n,
        n_arm=10,
        gamma=0.22,
        lr=0.012,
        hidden=32,
        rep_dim=16,
        alpha_ucb=0.15,
        update_interval=8,
        buffer_size=500,
    ):
        self.dim = int(dim)
        self.n = int(n)
        self.n_arm = int(n_arm)
        self.gamma = float(gamma)
        self.lr = float(lr)
        self.hidden = int(hidden)
        self.rep_dim = int(rep_dim)
        self.d = self.rep_dim
        self.alpha_ucb = float(alpha_ucb)
        self.update_interval = int(update_interval)
        self.buffer_size = int(buffer_size)
        self.device = get_device()

        self.t = 0
        self.u_count = np.zeros(self.n, dtype=np.int32)
        self.users = list(range(self.n))
        self.g = set(self.users)

        self.meta_fun = MetaInteractionNetwork(self.dim, hidden1=self.hidden, rep_dim=self.rep_dim).to(self.device)
        self.meta_opt = optim.Adam(self.meta_fun.parameters(), lr=self.lr)
        self.loss_fn = nn.MSELoss()

        self.S = np.broadcast_to(np.eye(self.d, dtype=np.float32), (self.n, self.d, self.d)).copy()
        self.Sinv = np.broadcast_to(np.eye(self.d, dtype=np.float32), (self.n, self.d, self.d)).copy()
        self.b = np.zeros((self.n, self.d), dtype=np.float32)
        self.theta = np.zeros((self.n, self.d), dtype=np.float32)

        self.history = deque(maxlen=self.buffer_size)
        self.last_pred = 0.0

    def last_layer_params(self):
        return self.meta_fun.last_layer_params()

    def _beta(self, N_eff, t):
        t_safe = max(int(t) + 1, 1)
        return self.alpha_ucb / math.sqrt(1.0 + 0.03 * min(N_eff, 500)) * math.sqrt(1.0 + 0.2 * math.log(t_safe))

    def select(self, u, context, t):
        self.t = t
        self.u_count[u] += 1
        x_t = torch.as_tensor(context, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            phi_t, y_meta_t = self.meta_fun(x_t, record=True)
            phi = phi_t.cpu().numpy()  # (K, d)
            y_meta = y_meta_t.squeeze(1).cpu().numpy()  # (K,)

        eye = np.eye(self.d, dtype=np.float32)
        if self.u_count[u] >= 8:
            # Fast vectorized item-dependent preference distance across candidate set A_t
            user_preds = phi @ self.theta.T  # (K, n)
            mean_diffs = np.abs(user_preds - user_preds[:, u : u + 1]).mean(axis=0)  # (n,)
            sim_mask = (self.u_count < 8) | (mean_diffs <= self.gamma)
            sim_mask[u] = True
            members = np.nonzero(sim_mask)[0]
            if len(members) < 5:
                members = np.arange(self.n)
            self.g = set(int(m) for m in members)
        else:
            members = np.arange(self.n)
            self.g = set(self.users)

        S_g = eye + (self.S[members] - eye).sum(axis=0)
        b_g = self.b[members].sum(axis=0)
        N_g = int(self.u_count[members].sum())
        Sinv_g = np.linalg.inv(S_g).astype(np.float32)
        theta_g = Sinv_g @ b_g
        quads = np.maximum(0.0, ((phi @ Sinv_g) * phi).sum(axis=1))

        u_w = min(0.20, 0.015 * float(self.u_count[u]))
        c_w = 0.35 - 0.5 * u_w
        m_w = 1.0 - c_w - u_w
        est = m_w * y_meta + c_w * (phi @ theta_g) + u_w * (phi @ self.theta[u])
        ucb_list = est + self._beta(N_g, t) * np.sqrt(quads)

        arm = int(np.argmax(ucb_list))
        self.last_pred = float(est[arm])
        self._cached_phi_x = phi[arm]
        self.meta_fun.last_h[1] = self.meta_fun.last_h[1][arm : arm + 1]
        self.meta_fun.last_h[2] = self.meta_fun.last_h[2][arm : arm + 1]
        return arm, self.g, ucb_list

    def _update_user_stats(self, u, phi_x, reward):
        self.S[u] += np.outer(phi_x, phi_x)
        self.Sinv[u] = sherman_morrison_update(self.Sinv[u], phi_x)
        self.b[u] += float(reward) * phi_x
        self.theta[u] = self.Sinv[u] @ self.b[u]

    def update(self, u, context_arm, reward, g):
        x_arr = np.asarray(context_arm, dtype=np.float32)
        phi_x = getattr(self, "_cached_phi_x", None)
        if phi_x is None:
            with torch.no_grad():
                x_t = torch.as_tensor(x_arr, dtype=torch.float32, device=self.device).unsqueeze(0)
                phi_t, _ = self.meta_fun(x_t, record=True)
                phi_x = phi_t.squeeze(0).cpu().numpy()
        self._cached_phi_x = None

        self._update_user_stats(u, phi_x, reward)
        self.history.append((int(u), x_arr, float(reward)))

        if (self.t + 1) % self.update_interval == 0:
            self._train_step(g)

    def _train_step(self, g, batch_size=28):
        if len(self.history) < batch_size:
            return
        if g and len(g) < self.n:
            cluster_items = [(x, y) for (uid, x, y) in self.history if uid in g]
        else:
            cluster_items = []

        if len(cluster_items) >= batch_size:
            n_c = int(0.75 * batch_size)
            n_m = batch_size - n_c
            c_batch = random.sample(cluster_items, n_c)
            m_batch = [(x, y) for (_, x, y) in random.sample(list(self.history), n_m)]
            batch = c_batch + m_batch
        else:
            batch = [(x, y) for (_, x, y) in random.sample(list(self.history), batch_size)]

        xs, ys = zip(*batch)
        x_b = torch.as_tensor(np.asarray(xs, dtype=np.float32), device=self.device)
        y_b = torch.as_tensor(np.asarray(ys, dtype=np.float32), device=self.device).unsqueeze(1)
        for _ in range(3):
            self.meta_opt.zero_grad()
            _, yp = self.meta_fun(x_b, record=False)
            loss = self.loss_fn(yp, y_b)
            loss.backward()
            self.meta_opt.step()

    def train_meta(self, g, t, train_limit=None, meta_lr=None, y=1):
        pass

    def train(self, u, t):
        return 0.0
