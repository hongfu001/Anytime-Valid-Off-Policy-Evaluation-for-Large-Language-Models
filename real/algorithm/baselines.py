

from __future__ import annotations

import numpy as np


class BettingCS:
    """Betting CS on a bounded score with conditional mean Delta.

    Y lies in [0, 1] with E[Y | past] = (Delta - lo)/(hi - lo), so Ville's inequality
    applies as in their proof.  The candidate grid (step `step` on the rescaled scale)
    is refined by `n_local` points within +-`local_half` of the truth, which is added
    as an exact evaluation point and excluded from the reported endpoints.
    """

    def __init__(self, alpha, lo, hi, truth, step=5e-4, local_half=0.02, n_local=2001,
                 c=0.5, sigma0_sq=0.25, strict=True):
        self.lo, self.d, self.strict = float(lo), float(hi - lo), strict
        if self.d <= 0:
            raise ValueError("degenerate score support")
        t0 = (truth - self.lo) / self.d
        tol = 0.0 if strict else 1e-12
        if not (-tol <= t0 <= 1 + tol):
            raise ValueError("truth outside the score support")
        nu = np.arange(0.0, 1.0 + step / 2, step)
        local = np.clip(t0 + np.linspace(-local_half, local_half, n_local), 0.0, 1.0)
        self.nu = np.unique(np.r_[nu, local, t0])
        self.truth_index = int(np.flatnonzero(self.nu == t0)[0])
        self.report_mask = self.nu != t0
        self.a_side = alpha / 2.0
        self.thr = np.log(1.0 / self.a_side)
        self.c, self.s0 = c, sigma0_sq
        self.logK = {"L": np.zeros_like(self.nu), "U": np.zeros_like(self.nu)}
        self.st = {k: dict(t=0, sum=0.0, ss=0.0) for k in "LU"}
        self.vals = []

    def _bet(self, side):
        st = self.st[side]
        t = st["t"] + 1
        sig2 = (self.s0 + st["ss"]) / t                       # sigma_hat^2_{t-1}
        lam = np.sqrt(2 * np.log(1 / self.a_side) / (sig2 * t * np.log(1 + t)))
        nu = self.nu if side == "L" else 1 - self.nu
        with np.errstate(divide="ignore"):
            cap = np.where(nu > 0, self.c / nu, np.inf)
        return np.minimum(lam, cap), nu

    def update(self, x):
        y = (x - self.lo) / self.d
        if self.strict and not (-1e-12 <= y <= 1 + 1e-12):
            raise ValueError("score outside its support bound")
        y = float(np.clip(y, 0.0, 1.0))
        for side, phi in (("L", y), ("U", 1.0 - y)):
            lam, nu = self._bet(side)
            self.logK[side] += np.log1p(lam * (phi - nu))
            st = self.st[side]
            st["t"] += 1
            st["sum"] += phi
            xbar = min(st["sum"] / st["t"], 1.0)
            st["ss"] += (phi - xbar) ** 2
        self.vals.append(y)

    def truth_log(self):
        return float(max(self.logK["L"][self.truth_index],
                         self.logK["U"][self.truth_index]))

    def interval(self):
        keepL = (self.logK["L"] < self.thr) & self.report_mask
        keepU = (self.logK["U"] < self.thr) & self.report_mask
        L = self.nu[keepL].min() if keepL.any() else 1.0
        U = self.nu[keepU].max() if keepU.any() else 0.0
        return self.lo + L * self.d, self.lo + U * self.d

    def estimate(self):
        return self.lo + float(np.mean(self.vals)) * self.d


class MOPELower:
    """Algorithm 2 lower CS: eq. (13) quadratic bets on the safe triangle,
    eq. (14) lower-wealth polynomial with threshold log(2/alpha)."""

    def __init__(self, wmax, alpha):
        if wmax <= 1:
            raise ValueError("MOPE needs wmax > 1")
        self.wmax = wmax
        self.psi = 2 - 4 * np.log(2)
        self.threshold = np.log(2 / alpha)
        self.bet = np.zeros(2)
        self.lower = 0.0
        self.n = 0
        self.sx = self.sy = self.sxx = self.sxy = self.syy = 0.0
        self.poly = np.zeros(3)
        self.violations = 0

    def solve_bet(self, A, b):
        # Exact maximization on a triangle: vertices, edge optima, interior.
        vertices = np.array([[1 / (2 * (1 - self.wmax)), 0], [0.5, 0], [0, 0.5]])
        candidates = list(vertices)
        for j in range(3):
            start = vertices[j]; direction = vertices[(j + 1) % 3] - start
            curvature = self.psi * (direction @ A @ direction)
            slope = 2 * self.psi * (direction @ A @ start) + b @ direction
            if curvature < 0:
                t = np.clip(-slope / (2 * curvature), 0, 1)
                candidates.append(start + t * direction)
        try:
            interior = np.linalg.solve(-2 * self.psi * A, b)
            l1, l2 = interior
            if (l2 >= 0 and l1 + l2 <= 0.5 and (1 - self.wmax) * l1 + l2 <= 0.5):
                candidates.append(interior)
        except np.linalg.LinAlgError:
            pass  # singular case has an optimum on an edge
        return max(candidates, key=lambda l: self.psi * (l @ A @ l) + b @ l).copy()

    def update(self, w, reward):
        if not (0 <= w <= self.wmax * (1 + 1e-12) and 0 <= reward <= 1):
            raise ValueError("MOPE input outside certified support")
        x, y = w - 1, w * reward
        l1, l2 = self.bet
        d = l1 * x + l2 * y
        if min(d, d - l2) < -0.5 - 1e-10:
            self.violations += 1
            raise ValueError("MOPE safe betting constraint violated")
        self.poly += [d + self.psi * d * d, -l2 - 2 * self.psi * d * l2, self.psi * l2 * l2]
        c, b, a = self.poly
        c -= self.threshold
        if a < 0:
            disc = b * b - 4 * a * c
            if disc >= 0:
                rootq = -0.5 * (b + np.copysign(np.sqrt(disc), b))
                roots = [rootq / a]
                if rootq != 0:
                    roots.append(c / rootq)
                left, right = min(roots), max(roots)
                if left <= self.lower <= right:
                    self.lower = min(1.0, max(self.lower, right))
        elif b < 0 and c + b * self.lower >= 0:
            self.lower = min(1.0, max(self.lower, -c / b))
        self.n += 1
        self.sx += x; self.sy += y
        self.sxx += x * x; self.sxy += x * y; self.syy += y * y
        v = self.lower
        A = np.array([[self.sxx, self.sxy - v * self.sx],
                      [self.sxy - v * self.sx, self.syy - 2 * v * self.sy + self.n * v * v]])
        bvec = np.array([self.sx, self.sy - self.n * v])
        self.bet = self.solve_bet(A, bvec)


class MOPEDifference:
    """MOPE for Delta = V^{pi_1} - V^{pi_0}: a two-sided MOPE CS for each policy at
    alpha/2 (lower CS on Y and on 1 - Y), differenced.  Policy k uses its importance
    weight w_k in [0, wmax] and the return Y in [0, 1], so E[w_k | past] = 1 and
    E[w_k Y | past] = V^{pi_k}."""

    def __init__(self, wmax, alpha):
        half = alpha / 2.0
        self.L = [MOPELower(wmax, half), MOPELower(wmax, half)]
        self.U = [MOPELower(wmax, half), MOPELower(wmax, half)]
        self.sum = np.zeros(2)
        self.n = 0

    def update(self, w0, y0, w1, y1):
        """w_k, y_k: weight and return passed to the CS of policy k (k = 0, 1)."""
        for k, w, y in ((0, w0, y0), (1, w1, y1)):
            self.L[k].update(w, y)
            self.U[k].update(w, 1.0 - y)
            self.sum[k] += w * y
        self.n += 1

    def interval(self):
        lo1, hi1 = self.L[1].lower, 1.0 - self.U[1].lower
        lo0, hi0 = self.L[0].lower, 1.0 - self.U[0].lower
        return lo1 - hi0, hi1 - lo0

    def estimate(self):
        return float((self.sum[1] - self.sum[0]) / max(self.n, 1))

    @property
    def violations(self):
        return sum(x.violations for x in self.L + self.U)
