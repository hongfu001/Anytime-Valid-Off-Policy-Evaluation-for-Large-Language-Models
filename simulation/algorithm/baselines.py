
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# MOPE (Karampatziakis, Mineiro & Ramdas 2021)
# ---------------------------------------------------------------------------
class MOPELower:
    """Algorithm 2 lower CS: eq. (13) quadratic bets on the safe triangle,
    eq. (14) lower-wealth polynomial with threshold log(2/alpha)."""

    def __init__(self, wmax, alpha):
        if wmax <= 1:
            raise ValueError("MOPE implementation requires wmax > 1")
        self.wmax = wmax
        self.psi = 2 - 4 * np.log(2)
        self.threshold = np.log(2 / alpha)
        self.bet = np.zeros(2)
        self.lower = 0.0
        self.n = 0
        self.sx = self.sy = self.sxx = self.sxy = self.syy = 0.0
        self.poly = np.zeros(3)  # constant, linear, quadratic in candidate v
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
        self.poly += [d + self.psi * d * d,
                      -l2 - 2 * self.psi * d * l2, self.psi * l2 * l2]
        c, b, a = self.poly
        c -= self.threshold
        if a < 0:
            discriminant = b * b - 4 * a * c
            if discriminant >= 0:
                # Stable quadratic roots.  Reject low values only when the
                # current lower endpoint lies in the superlevel region.
                rootq = -0.5 * (b + np.copysign(np.sqrt(discriminant), b))
                roots = [rootq / a]
                if rootq != 0: roots.append(c / rootq)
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


class MOPE:
    """Two-sided MOPE on the episode level: trajectory weight W in [0, wmax] and
    normalized return Y in [0, 1]; the interval is rescaled by `scale` (= gmax)."""

    def __init__(self, alpha, wmax, scale):
        self.wmax, self.scale = wmax, scale
        self.L = MOPELower(self.wmax, alpha)
        self.U = MOPELower(self.wmax, alpha)
        self.total = 0.0
        self.n = 0

    def update(self, w, g):
        self.L.update(w, g)
        self.U.update(w, 1 - g)
        self.total += w * g
        self.n += 1

    def interval(self):
        return self.L.lower * self.scale, (1 - self.U.lower) * self.scale

    def estimate(self):
        return self.total / self.n * self.scale

    @property
    def violations(self):
        return self.L.violations + self.U.violations


# ---------------------------------------------------------------------------
# Waudby-Smith, Wu, Ramdas, Karampatziakis & Mineiro (2024)
# ---------------------------------------------------------------------------
class BettingIW:
    """Theorem 1 confidence sequence with IW pseudo-outcomes (k_t = 0), bets eq. (14):
    lambda = sqrt(2 log(1/alpha') / (sigma_hat^2_{t-1} t log(1+t))) ^ c/nu'.
    Upper CS by mirroring, two-sided by a union bound (alpha/2 each side).
    `truth` (theta scale) is added to the candidate grid as an exact evaluation
    point and excluded from the reported endpoints; `scale` maps nu' to theta."""

    def __init__(self, alpha, truth, scale, c=0.5, sigma0_sq=0.25, step=0.0005):
        self.scale = scale
        self.nu = np.arange(0.0, 1.0 + step / 2, step)          # candidate nu' in [0,1]
        self.nu = np.unique(np.append(self.nu, truth / scale))
        self.truth_index = int(np.flatnonzero(self.nu == truth / scale)[0])
        self.report_mask = self.nu != truth / scale
        self.a_side = alpha / 2
        self.thr = np.log(1 / self.a_side)
        self.c, self.s0 = c, sigma0_sq
        self.logK = {"L": np.zeros_like(self.nu), "U": np.zeros_like(self.nu)}
        self.st = {k: dict(t=0, sum=0.0, ss=0.0) for k in "LU"}
        self.ws = []

    def _lam(self, side):
        st = self.st[side]
        t = st["t"] + 1                                        # current time index
        # sigma_hat^2_{t-1} = (sigma0^2 + sum_{i<=t-1}(xi_i - xibar_i)^2) / t
        sig2_prev = (self.s0 + st["ss"]) / t
        return np.sqrt(2 * np.log(1 / self.a_side) / (sig2_prev * t * np.log(1 + t)))

    def _bet(self, side):
        nu = self.nu if side == "L" else 1 - self.nu
        with np.errstate(divide="ignore"):
            cap = np.where(nu > 0, self.c / nu, np.inf)       # k_t = 0  ->  c / nu'
        return np.minimum(self._lam(side), cap), nu

    def update(self, w, g):
        for side, phi in (("L", w * g), ("U", w * (1 - g))):
            lam, nu = self._bet(side)
            self.logK[side] += np.log1p(lam * (phi - nu))
            st = self.st[side]
            st["t"] += 1
            st["sum"] += phi
            xibar = min(st["sum"] / st["t"], 1.0)              # xibar_t = mean ^ 1/(k+1)
            st["ss"] += (phi - xibar) ** 2
        self.ws.append(w * g)

    def interval(self):
        keepL = (self.logK["L"] < self.thr) & self.report_mask     # nu' not rejected (lower)
        keepU = (self.logK["U"] < self.thr) & self.report_mask     # 1-nu' not rejected (upper)
        L = self.nu[keepL].min() if keepL.any() else 1.0
        U = self.nu[keepU].max() if keepU.any() else 0.0
        return L * self.scale, U * self.scale                     # back to theta scale

    def estimate(self):
        return float(np.mean(self.ws)) * self.scale               # trajectory IS mean

    def truth_log(self):
        return float(max(self.logK[side][self.truth_index] for side in "LU"))


class BettingDR(BettingIW):
    """Theorem 1 with doubly robust pseudo-outcomes.

    Lower side (eq. (10)): phi_L = W Y - W rhat(S_0, A_0) + sum_a pi(a | S_0) rhat(S_0, a);
    upper side (eq. (11)) uses 1 - Y and 1 - rhat.  Both are >= -k with k = wmax.
    Bets (eq. (14)-(15)): lambda ^ c/(k + nu'), with sigma_hat^2 computed from
    xi = phi/(k+1) and xibar = mean(xi) ^ 1/(k+1).

    The reward predictor rhat_{i-1}(S_0, A_0) is the cell mean of the
    importance-weighted continuation return over earlier episodes, clipped to [0, 1].
    Because it depends on (S_0, A_0) only, E[W rhat(S_0, A_0) | F_{i-1}] =
    E_{S_0} sum_a pi(a|S_0) rhat(S_0, a) for every H, so the pseudo-outcome keeps
    conditional mean theta0 / gmax under adaptive logging.
    """

    def __init__(self, alpha, wmax, truth, scale, first_step_probs, states=(-1, 1),
                 c=0.5, sigma0_sq=0.25, step=0.0005):
        super().__init__(alpha, truth, scale, c=c, sigma0_sq=sigma0_sq, step=step)
        self.k = float(wmax)
        self.first_step_probs, self.states = first_step_probs, tuple(states)
        # predictor: cell sums of the continuation target, indexed [state, action]
        self.cell_sum = np.zeros((2, 2))
        self.cell_cnt = np.zeros((2, 2))
        self.violations = 0

    def _rhat(self, s0):
        j = self.states.index(s0)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.where(self.cell_cnt[j] > 0, self.cell_sum[j] / self.cell_cnt[j], 0.5)
        return np.clip(m, 0.0, 1.0)

    def _bet(self, side):
        nu = self.nu if side == "L" else 1 - self.nu
        return np.minimum(self._lam(side), self.c / (self.k + nu)), nu

    def update_episode(self, w, y, s0, a0, U, kappa):
        pi_a, b_a = self.first_step_probs(s0, U, kappa)
        rho_a = pi_a / b_a
        rhat = self._rhat(s0)
        phis = {}
        for side, yy, g in (("L", y, rhat), ("U", 1 - y, 1 - rhat)):
            phis[side] = w * yy - w * g[a0] + pi_a @ g
            if phis[side] < -self.k - 1e-9:
                self.violations += 1
                raise ValueError("DR pseudo-outcome below -k: wmax bound violated")
        for side, phi in phis.items():
            lam, nu = self._bet(side)
            self.logK[side] += np.log1p(lam * (phi - nu))
            st = self.st[side]
            xi = phi / (self.k + 1)
            st["t"] += 1
            st["sum"] += xi
            xibar = min(st["sum"] / st["t"], 1 / (self.k + 1))
            st["ss"] += (xi - xibar) ** 2
        self.ws.append(phis["L"])
        # predictor update (uses episode i only after its pseudo-outcome is formed)
        j = self.states.index(s0)
        self.cell_sum[j, a0] += (w / rho_a[a0]) * y
        self.cell_cnt[j, a0] += 1
