
from __future__ import annotations

import itertools

import numpy as np

from data import mmlu as mmlu_data
from data import musique as musique_data
from data.logging_policy import B_MIN, K_RHO
from model.scores import mmlu_scores, musique_scores, policy_scores

PILOT_SEED, PILOT_N = 987654, 5000


def local_grid(truth, sd, nmax, fine=321):
    """Uniform grid on [-1, 1] plus a fine local grid around the truth."""
    h = max(sd, 1e-8) / np.sqrt(nmax)
    local = truth + h * np.linspace(-40, 40, fine)
    return np.unique(np.r_[np.linspace(-1, 1, 401), local[(local >= -1) & (local <= 1)], truth])


# ---------------------------------------------------------------------------
# MMLU (H = 1)
# ---------------------------------------------------------------------------
def mmlu_target(S, Z, R, acc, kappa, nmax, r, fine=321):
    truth = float(R[:, 1].mean() - R[:, 0].mean())
    rng = np.random.default_rng(PILOT_SEED)
    j, a, b = mmlu_data.replay(S, acc, rng, PILOT_N, kappa)
    D, Cs, *_ = mmlu_scores(S, Z, R, j, a, b)
    mscale = max(D.std(), 1e-10) / np.maximum(Cs.std(0), 1e-10)   # moments on the score's scale
    grid = local_grid(truth, D.std(), nmax, fine)

    # |Psi_T - Psi_N| <= K_rho; moments are largest at the vertices rho in {1/0.6, 1/0.4}
    keep = np.r_[np.arange(r), 3 + np.arange(r)]
    f = np.column_stack([np.ones(len(S)), S, Z]).astype(float)
    c2max = 0.0
    for rho in (1 / (1 - B_MIN), K_RHO):
        for cT, cN in ((rho - 1, -1.0), (-1.0, rho - 1)):
            Bv = (np.hstack([cT * f, cN * f]) * mscale)[:, keep]
            c2max = max(c2max, float((Bv ** 2).sum(1).max()))
    KG = np.sqrt(np.maximum(K_RHO - grid, grid + K_RHO) ** 2 + c2max)
    return dict(truth=truth, mscale=mscale, grid=grid, KG=KG)


# ---------------------------------------------------------------------------
# MuSiQue (H = 2)
# ---------------------------------------------------------------------------
RHO_VALUES = (1 / (1 - B_MIN), K_RHO)          # nonzero one-step ratios lie in [1/0.6, 1/0.4]
MUSIQUE_WMAX = K_RHO ** 2                      # largest two-step weight
RMAX = {"accuracy": (0.5, 0.5), "final": (0.0, 1.0), "tokens": (0.5, 0.5)}


def musique_target(pool, contrast, channel, kappa, nmax, r, fine=321):
    P, Q = musique_data.parse_contrast(contrast)
    r1, r2, unit = musique_data.channel_rewards(pool, channel)
    truth = musique_data.path_value(r1, r2, P) - musique_data.path_value(r1, r2, Q)

    log = musique_data.replay(pool, np.random.default_rng(PILOT_SEED), PILOT_N, kappa)
    D, CP, CQ, *_ = musique_scores(log, r1, r2, P, Q, r)
    Cs = np.hstack([CP, CQ])
    mscale = max(D.std(), 1e-10) / np.maximum(Cs.std(0), 1e-10)
    grid = local_grid(truth, D.std(), nmax, fine)

    # The scores are multilinear in (q, R, 1/b): extremes over the vertices give exact bounds.
    m1, m2 = RMAX[channel]
    lo, hi, c2max = np.inf, -np.inf, 0.0
    for a1, a2, v1, v2, s in itertools.product((0, 1), (0, 1), RHO_VALUES, RHO_VALUES, (-1, 1)):
        b1 = 1 / v1 if a1 == 1 else 1 - 1 / v1
        b2 = 1 / v2 if a2 == 1 else 1 - 1 / v2
        for x1, x2, q1P, q2P, q1Q, q2Q in itertools.product(
                (0, m1), (0, m2), (0, m1 + m2), (0, m2), (0, m1 + m2), (0, m2)):
            pP, _, cP = policy_scores(P, s, a1, a2, b1, b2, x1, x2, q1P, q2P, r)
            pQ, _, cQ = policy_scores(Q, s, a1, a2, b1, b2, x1, x2, q1Q, q2Q, r)
            lo, hi = min(lo, pP - pQ), max(hi, pP - pQ)
            c2max = max(c2max, float(((np.r_[cP, cQ] * mscale) ** 2).sum()))
    KG = np.sqrt(np.maximum(hi - grid, grid - lo) ** 2 + c2max)
    return dict(contrast=contrast, channel=channel, P=P, Q=Q, truth=truth, unit=unit,
                mscale=mscale, grid=grid, KG=KG, psi_range=(lo, hi))


# ---------------------------------------------------------------------------
# HotpotQA (H = 1)
# ---------------------------------------------------------------------------
def hotpotqa_target(truth, r, grid_step):
    """Uniform grid on [-1, 1] plus the truth; deterministic score bounds:
    |q| <= 1 and rewards in [0, 1] give |psi| <= 1 + K_rho, and ||f|| <= sqrt(r)."""
    psi_abs = 1.0 + K_RHO
    c_norm = K_RHO * np.sqrt(max(r, 1))
    grid = np.arange(-1.0, 1.0 + grid_step, grid_step)
    grid = np.unique(np.append(grid, truth))
    KG = np.sqrt(np.maximum(np.abs(psi_abs - grid), np.abs(grid + psi_abs)) ** 2
                 + (c_norm ** 2 if r else 0.0))
    return dict(truth=truth, grid=grid, KG=KG, psi_abs=psi_abs, c_norm=c_norm)
