

from __future__ import annotations

import itertools

import numpy as np

from data.environment import ACTIONS, REWARDS, STATES, b1, pi1
from model.working_q import f_full, fbar


def episode_scores(env, s0, steps, U, kappa, qf):
    """DR score Psi(q) and calibration moments C (3,) of one trajectory.
    steps: sequence of (a, r, s_next)."""
    H, GAMMA = env.H, env.gamma
    s, ap, rp, W = s0, 0, 0, 1.0

    def vb(t, s, ap, rp):
        pt = pi1(s, rp)
        return (1 - pt) * qf(t, s, ap, rp, 0) + pt * qf(t, s, ap, rp, 1)

    psi = vb(0, s, ap, rp)
    C = np.zeros(3)
    for t, (a, r, sn) in enumerate(steps):
        pb, pt = b1(s, rp, t, U, kappa), pi1(s, rp)
        rho = (pt if a else 1 - pt) / (pb if a else 1 - pb)
        Wprev, W = W, W * rho
        vnext = vb(t + 1, sn, a, r) if t + 1 < H else 0.0
        psi += GAMMA**t * W * (r + GAMMA * vnext - qf(t, s, ap, rp, a))
        C += GAMMA**t * Wprev * (rho * f_full(t, s, ap, rp, a) - fbar(t, s, ap, rp))
        s, ap, rp = sn, a, r
    return psi, C


def score_support(env, kappa, qf):
    """Enumerate (Psi, ||C[:r]||^2 for r = 0..3) over all trajectories and a
    101-point grid of U in [-1, 1]."""
    trip = list(itertools.product(ACTIONS, REWARDS, STATES))
    pts = []
    for U in np.linspace(-1, 1, 101):
        for s0 in STATES:
            for steps in itertools.product(trip, repeat=env.H):
                psi, C = episode_scores(env, s0, steps, U, kappa, qf)
                pts.append((psi, *np.cumsum(np.concatenate([[0.0], C**2]))))
    pts = np.unique(np.round(np.array(pts), 12), axis=0)
    return pts[:, 0], pts[:, 1:]


def sup_norm_G(theta_grid, psi_pts, c2_pts):
    """K_G(theta) = sup over the support of ||(psi - theta, C[:r])||.
    max_k (psi_k - th)^2 + c2_k = th^2 + max_k (psi_k^2 + c2_k - 2 th psi_k)."""
    a = psi_pts**2 + c2_pts
    out = np.full(theta_grid.shape, -np.inf)
    for i in range(0, len(psi_pts), 20000):
        out = np.maximum(out, (a[i:i + 20000, None] - 2 * theta_grid[None, :] * psi_pts[i:i + 20000, None]).max(0))
    return np.sqrt(theta_grid**2 + out)
