
from __future__ import annotations

import numpy as np
from scipy.special import expit

GAMMA = 0.9
STATES = (-1, 1)
ACTIONS = (0, 1)
REWARDS = (0, 1)
B_MIN = 0.4                     # behavior probabilities lie in (0.4, 0.6)


def p_snext1(s, a, ap):
    """P(S_{t+1} = 1 | S_t = s, A_t = a, A_{t-1} = ap)."""
    return float(expit(-0.25 + 0.65 * s + 0.80 * a - 0.45 * s * a + 0.35 * ap))


def p_reward1(s, a, ap, rp):
    """P(R_t = 1 | S_t = s, A_t = a, A_{t-1} = ap, R_{t-1} = rp)."""
    return float(expit(-0.40 + 0.75 * s + 0.85 * a + 0.30 * s * a + 0.25 * rp - 0.20 * ap))


def pi1(s, rp):
    """Target policy: probability of action 1."""
    return float(expit(0.05 + 0.22 * s - 0.10 * rp))


def b1(s, rp, t, U, kappa):
    """Adaptive behavior policy: probability of action 1, always in (0.4, 0.6)."""
    return 0.4 + 0.2 * float(expit(-0.20 + 0.40 * s + 0.20 * rp + 0.15 * t + kappa * U))


class Environment:
    """Episodic environment with horizon H, exact Q^pi and theta0."""

    def __init__(self, H):
        self.H = H
        self.gamma = GAMMA
        Q, V = {}, {}
        for s in STATES:
            for ap in ACTIONS:
                for rp in REWARDS:
                    V[(H, s, ap, rp)] = 0.0
        for t in range(H - 1, -1, -1):
            for s in STATES:
                for ap in ACTIONS:
                    for rp in REWARDS:
                        for a in ACTIONS:
                            pr, ps, val = p_reward1(s, a, ap, rp), p_snext1(s, a, ap), 0.0
                            for r in REWARDS:
                                rr = pr if r == 1 else 1 - pr
                                for sn in STATES:
                                    pp = ps if sn == 1 else 1 - ps
                                    val += rr * pp * (r + GAMMA * V[(t + 1, sn, a, r)])
                            Q[(t, s, ap, rp, a)] = val
                        p = pi1(s, rp)
                        V[(t, s, ap, rp)] = (1 - p) * Q[(t, s, ap, rp, 0)] + p * Q[(t, s, ap, rp, 1)]
        self.Q, self.V = Q, V
        self.theta0 = 0.5 * V[(0, -1, 0, 0)] + 0.5 * V[(0, 1, 0, 0)]
        # largest discounted return and return-to-go G_t (G_H = 0)
        self.gmax = sum(GAMMA**t for t in range(H))
        self.g_to_go = [sum(GAMMA**(u - t) for u in range(t, H)) for t in range(H + 1)]
        # bound on one-step importance ratios and on the trajectory weight
        max_pi = max(max(pi1(s, rp), 1 - pi1(s, rp)) for s in STATES for rp in REWARDS)
        self.k_rho = max_pi / B_MIN
        self.wmax = (max_pi / B_MIN) ** H

    def simulate_episode(self, rng, U, kappa):
        """Draw one episode under the behavior policy.

        Returns (s0, steps, total) with steps = [(a, r, s_next), ...] and the
        undiscounted reward total, which drives the adaptive logging statistic U.
        """
        s = 1 if rng.random() < 0.5 else -1
        s0, ap, rp, steps, total = s, 0, 0, [], 0
        for t in range(self.H):
            a = 1 if rng.random() < b1(s, rp, t, U, kappa) else 0
            r = 1 if rng.random() < p_reward1(s, a, ap, rp) else 0
            sn = 1 if rng.random() < p_snext1(s, a, ap) else -1
            steps.append((a, r, sn))
            total += r
            s, ap, rp = sn, a, r
        return s0, steps, total

    def trajectory_iw(self, s0, steps, U, kappa):
        """Episode as one bandit round (used by the baselines): trajectory weight
        W = prod pi/b and normalized return Y = sum gamma^t R_t / sum gamma^t."""
        s, rp, w, G = s0, 0, 1.0, 0.0
        for t, (a, r, sn) in enumerate(steps):
            pb, pt = b1(s, rp, t, U, kappa), pi1(s, rp)
            w *= (pt if a else 1 - pt) / (pb if a else 1 - pb)
            G += GAMMA**t * r
            s, rp = sn, r
        return w, G / self.gmax

    @staticmethod
    def first_step_probs(s0, U, kappa):
        """Target and behavior probabilities of actions (0, 1) at t = 0."""
        p, q = pi1(s0, 0), b1(s0, 0, 0, U, kappa)
        return np.array([1 - p, p]), np.array([1 - q, q])
