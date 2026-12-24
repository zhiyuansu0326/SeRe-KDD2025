import math
import numpy as np
import torch
import torch.nn as nn


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sherman_morrison_update(Sinv, x):
    """Rank-1 inverse update for (S + x x^T)^{-1} in O(d^2)."""
    Sx = Sinv @ x
    denom = 1.0 + float(x @ Sx)
    return Sinv - np.outer(Sx, Sx) / denom


def reset_shallow_coord(S, Sinv, b, theta, coord):
    """
    Zero out outgoing linear head coordinate when representation unit `coord`
    in the penultimate hidden layer is reinitialized, preserving prediction continuity
    and restoring prior exploration variance 1.0 along the refreshed feature axis.
    """
    S[coord, :] = 0.0
    S[:, coord] = 0.0
    S[coord, coord] = 1.0
    b[coord] = 0.0
    Sinv[:] = np.linalg.inv(S).astype(np.float32)
    theta[:] = (Sinv @ b).astype(np.float32)


class RepresentationNetwork(nn.Module):
    """
    Two-hidden-layer ReLU network supporting deep representation + shallow exploration
    (CLUB-N, SCLUB-N, LOCB-N) as well as collaborative meta neural bandits (M-CNB).
    Hidden layers 1 and 2 are managed by SeRe; final output layer fc_out is excluded.
    """

    def __init__(self, in_dim, hidden1=28, rep_dim=14):
        super().__init__()
        self.raw_dim = int(in_dim)
        self.half = self.raw_dim // 2
        self.in_dim = self.raw_dim + self.half
        self.hidden1 = hidden1
        self.rep_dim = rep_dim
        self.fc1 = nn.Linear(self.in_dim, hidden1)
        self.fc2 = nn.Linear(hidden1, rep_dim)
        self.fc_out = nn.Linear(rep_dim, 1)
        self.activate = nn.ReLU()
        self.last_h = {}

    def forward(self, x, record=False):
        inter = x[:, : self.half] * x[:, self.half : 2 * self.half]
        x_aug = torch.cat([x, 0.9 * inter], dim=-1)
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


class PHADetector:
    """
    Page-Hinkley-Absolute (PHA) change-point detector (Section 4.2).
    Tracks denoised exponential moving prediction residual e_t = (1 - beta_e) e_{t-1} + beta_e (r_t - r_hat_t)
    so zero-mean Bernoulli noise cancels while bidirectional preference drift (|e_t| > delta) triggers
    rapid adaptation, followed by post-detection statistic reset.
    """

    def __init__(
        self,
        rho_min=0.0040,
        rho_max=0.08,
        delta=0.07,
        threshold=0.65,
        alpha=0.04,
        beta_e=0.05,
        boost_steps=10,
        min_alarm_gap=180,
    ):
        self.rho_min = float(rho_min)
        self.rho_max = float(rho_max)
        self.rho = float(rho_min)
        self.delta = float(delta)
        self.threshold = float(threshold)
        self.alpha = float(alpha)
        self.beta_e = float(beta_e)
        self.boost_steps = int(boost_steps)
        self.min_alarm_gap = int(min_alarm_gap)

        self.e_ema = 0.0
        self.pha = 0.0
        self.pha_min = 0.0
        self.boost_remaining = 0
        self.alarm_steps = []
        self.step_idx = 0

    def update(self, reward, pred_reward):
        self.step_idx += 1
        pred_clipped = min(1.0, max(0.0, float(pred_reward)))
        resid = float(reward) - pred_clipped
        self.e_ema = (1.0 - self.beta_e) * self.e_ema + self.beta_e * resid

        self.pha += abs(self.e_ema) - self.delta
        self.pha_min = min(self.pha_min, self.pha)
        deviation = self.pha - self.pha_min

        can_alarm = (self.step_idx >= 120) and (
            (not self.alarm_steps) or (self.step_idx - self.alarm_steps[-1] >= self.min_alarm_gap)
        )
        if can_alarm and deviation > self.threshold:
            self.rho = self.rho_max
            self.boost_remaining = self.boost_steps
            self.pha = 0.0
            self.pha_min = 0.0
            self.e_ema = 0.0
            self.alarm_steps.append(self.step_idx)
            return self.rho, True

        if self.boost_remaining > 0:
            self.boost_remaining -= 1
            self.rho = self.rho_max
            return self.rho, False

        self.rho = min(self.rho_max, self.rho_min + self.alpha * deviation)
        return self.rho, False


class SeReUnitManager:
    """
    Selective Reinitialization (Algorithm 1) operating strictly on hidden layers.
    - Contribution utility (Eq. 3): u_{l,i} <- eta * u_{l,i} + (1-eta) * |h_{l,i}| * sum_j |w_{l,i,j}|
      where w_{l,i,j} are outgoing weights to layer l+1.
    - Reinitializes lowest-utility matured unit (age > m): Kaiming Uniform incoming weights,
      zero outgoing weights, and cleared Adam moment slices.
    """

    def __init__(self, network, eta=0.9, maturity_threshold=100, gen_seed=12345):
        self.net = network
        self.eta = float(eta)
        self.maturity_threshold = int(maturity_threshold)
        dev = next(network.parameters()).device
        self.gen = torch.Generator(device=dev)
        self.gen.manual_seed(int(gen_seed))
        self.layers = [
            (1, network.fc1, network.fc2),
            (2, network.fc2, network.fc_out),
        ]
        self.utils = {
            idx: torch.zeros(curr.out_features, device=dev)
            for idx, curr, _ in self.layers
        }
        self.ages = {
            idx: torch.zeros(curr.out_features, device=dev)
            for idx, curr, _ in self.layers
        }
        self.counters = {idx: 0.0 for idx, _, _ in self.layers}
        self.reinit_steps = []
        self.total_units_reinitialized = 0

    @staticmethod
    def _reset_adam_slices(optimizer, curr_fc, next_fc, unit_idx):
        if optimizer is None:
            return
        if curr_fc.weight in optimizer.state:
            st = optimizer.state[curr_fc.weight]
            if "exp_avg" in st:
                st["exp_avg"][unit_idx] = 0.0
                st["exp_avg_sq"][unit_idx] = 0.0
        if curr_fc.bias is not None and curr_fc.bias in optimizer.state:
            st = optimizer.state[curr_fc.bias]
            if "exp_avg" in st:
                st["exp_avg"][unit_idx] = 0.0
                st["exp_avg_sq"][unit_idx] = 0.0
        if next_fc.weight in optimizer.state:
            st = optimizer.state[next_fc.weight]
            if "exp_avg" in st:
                st["exp_avg"][:, unit_idx] = 0.0
                st["exp_avg_sq"][:, unit_idx] = 0.0

    def observe_and_age(self):
        """Update running contribution utility (Eq. 3) and unit age at each round."""
        for idx, _, next_fc in self.layers:
            if idx not in self.net.last_h:
                continue
            h = self.net.last_h[idx]
            h_abs = h.abs().mean(dim=0) if h.ndim > 1 else h.abs()
            w_out_l1 = next_fc.weight.detach().abs().sum(dim=0)
            self.utils[idx] = self.eta * self.utils[idx] + (1.0 - self.eta) * (h_abs * w_out_l1)
            self.ages[idx] += 1

    def maybe_reinitialize(self, rho, round_idx, optimizer=None):
        """Accumulate replacement counter on network update steps and reset lowest-utility units."""
        fired = False
        reinit_rep_units = []

        for idx, curr_fc, next_fc in self.layers:
            mature_mask = self.ages[idx] > self.maturity_threshold
            s_m = int(mature_mask.sum().item())
            self.counters[idx] += float(rho) * s_m

            while self.counters[idx] >= 1.0 and s_m > 0:
                fired = True
                self.total_units_reinitialized += 1

                mature_indices = torch.nonzero(mature_mask, as_tuple=False).squeeze(1)
                bias_corr = 1.0 - torch.pow(self.eta, self.ages[idx][mature_indices])
                mature_utils = self.utils[idx][mature_indices] / torch.clamp(bias_corr, min=1e-6)
                tilde_i = int(mature_indices[torch.argmin(mature_utils)].item())

                bound = math.sqrt(6.0 / curr_fc.in_features)
                curr_fc.weight.data[tilde_i].uniform_(-bound, bound, generator=self.gen)
                if curr_fc.bias is not None:
                    curr_fc.bias.data[tilde_i] = 0.0

                next_fc.weight.data[:, tilde_i] = 0.0
                self._reset_adam_slices(optimizer, curr_fc, next_fc, tilde_i)

                self.utils[idx][tilde_i] = 0.0
                self.ages[idx][tilde_i] = 0.0
                self.counters[idx] -= 1.0

                if idx == 2:
                    reinit_rep_units.append(tilde_i)

                mature_mask = self.ages[idx] > self.maturity_threshold
                s_m = int(mature_mask.sum().item())

        if fired:
            self.reinit_steps.append(int(round_idx))
        return reinit_rep_units
