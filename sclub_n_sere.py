import numpy as np
import torch
from sclub_n import SCLUB_N
from sere import PHADetector, SeReUnitManager, reset_shallow_coord


class SCLUB_N_SERE(SCLUB_N):
    """SeRe-enhanced SCLUB-N with PHA adaptive drift detection and selective unit reinitialization."""

    def __init__(
        self,
        nu,
        d,
        eta=0.9,
        maturity_threshold=100,
        rho_min=0.0040,
        rho_max=0.08,
        pha_delta=0.07,
        pha_threshold=0.65,
        alpha=0.04,
        **kwargs,
    ):
        super().__init__(nu=nu, d=d, **kwargs)
        self.pha = PHADetector(
            rho_min=rho_min,
            rho_max=rho_max,
            delta=pha_delta,
            threshold=pha_threshold,
            alpha=alpha,
        )
        self.sere = SeReUnitManager(
            self.network,
            eta=eta,
            maturity_threshold=maturity_threshold,
        )

    def _discount_shallow_on_drift(self, zeta=0.25):
        eye = np.eye(self.d, dtype=np.float32)
        for k in range(self.nu):
            self.S[k] = zeta * self.S[k] + (1.0 - zeta) * eye
            self.Sinv[k] = np.linalg.inv(self.S[k]).astype(np.float32)
            self.b[k] *= zeta
            self.theta[k] = self.Sinv[k] @ self.b[k]
        self.N = np.maximum(1, (self.N * zeta).astype(np.int32))
        for cl in self.clusters.values():
            cl.S = sum((self.S[u] - eye for u in cl.users), eye.copy())
            cl.b = sum((self.b[u] for u in cl.users), np.zeros(self.d, dtype=np.float32))
            cl.N = int(sum(self.N[u] for u in cl.users))
            cl.Sinv = np.linalg.inv(cl.S).astype(np.float32)
            cl.theta = cl.Sinv @ cl.b
        while len(self.history) > 80:
            self.history.popleft()

    def _zero_rep_coords(self, coords):
        for coord in coords:
            for k in range(self.nu):
                reset_shallow_coord(self.S[k], self.Sinv[k], self.b[k], self.theta[k], coord)
            for cl in self.clusters.values():
                reset_shallow_coord(cl.S, cl.Sinv, cl.b, cl.theta, coord)

    def store_info(self, i, x, y, t, r=None, br=1.0):
        pred_val = self.last_pred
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

        rho, drift = self.pha.update(y, pred_val)
        if drift:
            self._discount_shallow_on_drift(zeta=0.25)

        self.sere.observe_and_age()
        if self.current_step % self.update_interval == 0:
            self.train_network()
            reset_coords = self.sere.maybe_reinitialize(rho, round_idx=self.current_step, optimizer=self.optimizer)
            if reset_coords:
                self._zero_rep_coords(reset_coords)
