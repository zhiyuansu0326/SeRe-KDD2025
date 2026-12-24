import numpy as np
import torch
from mcnb import MCNB
from sere import PHADetector, SeReUnitManager, reset_shallow_coord


class MCNB_SERE(MCNB):
    """
    SeRe-enhanced M-CNB (Algorithm 2).
    Combines item-dependent meta clustering of neural bandits with PHA adaptive drift detection,
    Selective Reinitialization (Algorithm 1) of low-utility matured hidden units, and coordinate-aligned
    sufficient statistic refreshing.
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
        eta=0.9,
        maturity_threshold=100,
        rho_min=0.0040,
        rho_max=0.08,
        pha_delta=0.07,
        pha_threshold=0.65,
        alpha=0.04,
        **kwargs,
    ):
        super().__init__(
            dim=dim,
            n=n,
            n_arm=n_arm,
            gamma=gamma,
            lr=lr,
            hidden=hidden,
            rep_dim=rep_dim,
            alpha_ucb=alpha_ucb,
            **kwargs,
        )
        self.pha = PHADetector(
            rho_min=rho_min,
            rho_max=rho_max,
            delta=pha_delta,
            threshold=pha_threshold,
            alpha=alpha,
        )
        self.sere = SeReUnitManager(
            self.meta_fun,
            eta=eta,
            maturity_threshold=maturity_threshold,
        )

    def _discount_user_stats_on_drift(self, zeta=0.25):
        eye = np.eye(self.d, dtype=np.float32)
        for u in range(self.n):
            self.S[u] = zeta * self.S[u] + (1.0 - zeta) * eye
            self.Sinv[u] = np.linalg.inv(self.S[u]).astype(np.float32)
            self.b[u] *= zeta
            self.theta[u] = self.Sinv[u] @ self.b[u]
        self.u_count = np.maximum(1, (self.u_count * zeta).astype(np.int32))
        while len(self.history) > 80:
            self.history.popleft()

    def _zero_rep_coords(self, coords):
        for coord in coords:
            for u in range(self.n):
                reset_shallow_coord(self.S[u], self.Sinv[u], self.b[u], self.theta[u], coord)

    def update(self, u, context_arm, reward, g):
        pred_reward = self.last_pred
        rho, drift = self.pha.update(reward, pred_reward)
        if drift:
            self._discount_user_stats_on_drift(zeta=0.25)

        super().update(u, context_arm, reward, g)
        self.sere.observe_and_age()

        if (self.t + 1) % self.update_interval == 0:
            reset_coords = self.sere.maybe_reinitialize(rho, round_idx=self.t + 1, optimizer=self.meta_opt)
            if reset_coords:
                self._zero_rep_coords(reset_coords)
