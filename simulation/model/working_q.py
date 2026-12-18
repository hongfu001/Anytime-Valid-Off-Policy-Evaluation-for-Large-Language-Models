
from __future__ import annotations

import numpy as np

from data.environment import pi1

C0 = np.array([0.25, -0.45, 0.35])
DELTA, ETA = 0.65, 0.22


def f_full(t, s, ap, rp, a):
    """f_t(h, a) = (1, a, s a)."""
    return np.array([1.0, float(a), float(s * a)])


def fbar(t, s, ap, rp):
    """sum_a pi_t(a | h) f_t(h, a)."""
    p = pi1(s, rp)
    return (1 - p) * f_full(t, s, ap, rp, 0) + p * f_full(t, s, ap, rp, 1)


def g_omit(t, s, ap, rp, a):
    """Out-of-span error: C(s(1 - a)) involves s(rho - 1), which is not a linear
    combination of C(1), C(a), C(sa), so the error is out of span for every H."""
    return float(rp * a + 0.5 * s * (1 - a))


def make_q(env):
    """Working q_t(h, a) = Q^pi_t(h, a) - u_1 - u_2."""
    Q = env.Q

    def q(t, s, ap, rp, a):
        return Q[(t, s, ap, rp, a)] - DELTA * C0 @ f_full(t, s, ap, rp, a) - ETA * g_omit(t, s, ap, rp, a)

    return q
