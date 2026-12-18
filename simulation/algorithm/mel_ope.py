
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


class EProcessCS:
    """MEL-OPE confidence sequence on a theta grid (vectorised over theta).

    r     : number of calibration moments.
    truth : exact evaluation point on the grid; it is used for coverage and excluded
            from the reported endpoints.
    """

    def __init__(self, grid, KG, r, alpha, Ka=1.0, eta=0.9, n_nodes=41, min_hist=8, truth=None):
        self.grid, self.Ka, self.min_hist, self.truth = grid, Ka, min_hist, truth
        nodes, w = np.polynomial.legendre.leggauss(n_nodes)
        bmax = eta / (Ka * KG)                                        # (T,)
        self.betas = bmax[:, None] * nodes[None, :]                  # (T, K)
        self.logw = np.log(w / w.sum())
        self.logM = np.zeros_like(self.betas)
        self.max_logE = np.full(len(grid), -np.inf)
        self.thr = np.log(1 / alpha)
        self.m = 0
        self.s1 = self.s2 = 0.0
        self.r = int(r)
        self.sB, self.sPB, self.sBB = np.zeros(self.r), np.zeros(self.r), np.zeros((self.r, self.r))
        self.violations = 0

    def _direction(self):
        """a_{i-1}(theta) proportional to Omega_{i-1}(theta)^{-1} e_1."""
        T, th, m = len(self.grid), self.grid, self.m
        if m < self.min_hist:
            a = np.zeros((T, self.r + 1)); a[:, 0] = 1.0
            return a
        Om = np.empty((T, self.r + 1, self.r + 1))
        Om[:, 0, 0] = self.s2 - 2 * th * self.s1 + m * th**2
        cross = self.sPB[None, :] - th[:, None] * self.sB[None, :]
        Om[:, 0, 1:] = cross
        Om[:, 1:, 0] = cross
        Om[:, 1:, 1:] = self.sBB[None]
        Om = Om / m + m**-0.25 * np.eye(self.r + 1)[None]
        x = np.linalg.solve(Om, np.broadcast_to(np.eye(self.r + 1)[:, :1], (T, self.r + 1, 1)))[..., 0]
        a = x / np.sqrt(x[:, :1])                                      # x[:,0] = e1' Om^-1 e1
        nrm = np.linalg.norm(a, axis=1, keepdims=True)
        return np.where(nrm > self.Ka, a * self.Ka / nrm, a)

    def update(self, psi, C):
        C = np.asarray(C)[:self.r]
        a = self._direction()
        S = a[:, 0] * (psi - self.grid) + a[:, 1:] @ C
        fac = 1 + self.betas * S[:, None]
        self.violations += int((fac <= 0).any())
        self.logM += np.log(np.maximum(fac, 1e-300))
        logE = logsumexp(self.logM + self.logw[None, :], axis=1)
        self.max_logE = np.maximum(self.max_logE, logE)
        # sufficient statistics for the next (predictable) direction
        self.m += 1
        self.s1 += psi; self.s2 += psi * psi
        self.sB += C; self.sPB += psi * C; self.sBB += np.outer(C, C)

    def interval(self):
        """Endpoints of {theta : max_k log E_k(theta) < log(1/alpha)}, with the
        threshold crossing located by linear interpolation between grid points."""
        mask = self.grid != self.truth if self.truth is not None else np.ones(len(self.grid), bool)
        g, v, t = self.grid[mask], self.max_logE[mask], self.thr
        idx = np.flatnonzero(v < t)
        if idx.size == 0:
            return np.nan, np.nan

        def cross(i_in, i_out):
            if i_out < 0 or i_out >= len(g) or not np.isfinite(v[i_out]):
                return g[i_in]
            w = (t - v[i_in]) / (v[i_out] - v[i_in])
            return g[i_in] + np.clip(w, 0.0, 1.0) * (g[i_out] - g[i_in])

        return cross(idx[0], idx[0] - 1), cross(idx[-1], idx[-1] + 1)

    def contains(self, theta):
        indices = np.flatnonzero(self.grid == theta)
        if len(indices) != 1:
            raise ValueError("Exact evaluation point missing; do not use adjacent grid points")
        return bool(self.max_logE[indices[0]] < self.thr)

    def truth_max_log_e(self):
        return float(self.max_logE[np.flatnonzero(self.grid == self.truth)[0]])


# ---------------------------------------------------------------------------
# Profile-EL point estimate
# ---------------------------------------------------------------------------
def el_stat(G, tol=1e-10, maxit=80):
    """-2 log R for H0: E[G] = 0 (dual Newton).  Returns (stat, lambda, converged)."""
    G = np.asarray(G, float)
    if G.ndim == 1:
        G = G[:, None]
    lam = np.zeros(G.shape[1])
    for _ in range(maxit):
        d = 1.0 + G @ lam
        grad = (G / d[:, None]).sum(0)
        if np.linalg.norm(grad) < tol * max(1.0, len(G)):
            return float(2 * np.log(d).sum()), lam, True
        Hm = (G.T * d**-2) @ G
        try:
            step = np.linalg.solve(Hm, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(Hm) @ grad
        curr, fac = np.log(d).sum(), 1.0
        for _ in range(50):
            dc = 1 + G @ (lam + fac * step)
            if dc.min() > 1e-12 and np.log(dc).sum() >= curr - 1e-12:
                lam = lam + fac * step
                break
            fac *= 0.5
        else:
            return np.inf, lam, False
    return float(2 * np.log(1 + G @ lam).sum()), lam, False


def el_theta_hat(psi, B):
    """Profile-EL estimate: EL weights from the calibration moments only."""
    if B.shape[1] == 0:
        return float(np.mean(psi))
    J, lam, ok = el_stat(B)
    if not np.isfinite(J):
        return np.nan
    w = 1 / (1 + B @ lam)
    return float(w @ psi / w.sum())
