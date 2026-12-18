
from __future__ import annotations

from scipy.special import expit

B_MIN = 0.4
K_RHO = 1.0 / B_MIN                      # largest one-step importance ratio, 2.5


def behavior(s, r_prev, t, U, kappa):
    """Probability that the logging policy picks action 1 (thinking / IRCoT)."""
    return B_MIN + 0.2 * expit(-0.20 + 0.40 * s + 0.20 * r_prev + 0.15 * t + kappa * U)
