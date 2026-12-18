
from __future__ import annotations

import numpy as np

from model.working_q import CellQ, PathQ


# ---------------------------------------------------------------------------
# H = 1: MMLU (per-arm moments)
# ---------------------------------------------------------------------------
def mmlu_episode(s, z, a, b1, q, y):
    """Contrast scores of one MMLU episode (arm 0 = non-thinking, arm 1 = thinking).

    Returns the DR contrast Psi_T - Psi_N, the per-arm calibration moments
    C = ((rho_T - 1) f, (rho_N - 1) f) with f = (1, S, Z), the importance ratios
    and the IW contrast w_T Y_T - [1 - w_N (1 - Y_N)] of Waudby-Smith et al.
    (2024, Section 3.1)."""
    rho = np.array([(1 - a) / (1 - b1), a / b1])
    psi = q + rho * (y - q)
    f = np.array([1.0, s, z])
    C = np.concatenate([(rho[1] - 1) * f, (rho[0] - 1) * f])
    yT, yN = (y if a == 1 else 0.0), (y if a == 0 else 0.0)
    iw = rho[1] * yT - (1 - rho[0] * (1 - yN))
    return psi[1] - psi[0], C, rho, iw


def mmlu_scores(S, Z, R, j, a, b):
    """Scores of a logged MMLU stream for the outcome with rewards R (pool x 2)."""
    n = len(j)
    D, C, rho, y, iw = np.empty(n), np.empty((n, 6)), np.empty((n, 2)), np.empty(n), np.empty(n)
    q = CellQ(4, default=0.0)
    for i in range(n):
        s, z, ai = S[j[i]], Z[j[i]], int(a[i])
        cell = CellQ.cell(s, z)
        y[i] = R[j[i], ai]
        D[i], C[i], rho[i], iw[i] = mmlu_episode(s, z, ai, b[i], q.predict(cell), y[i])
        q.update(ai, cell, y[i])
    return D, C, rho, y, iw


# ---------------------------------------------------------------------------
# H = 1: HotpotQA (contrast of the moments)
# ---------------------------------------------------------------------------
def hotpotqa_episode(a, r, b, q, f):
    """DR contrast score and calibration moments of one HotpotQA episode.

    rho1 = 1{A=1}/b, rho0 = 1{A=0}/(1-b); exactly one is nonzero.
        psi = (q1 - q0) + rho1 (r - q1) - rho0 (r - q0)      E[psi | past] = Delta
        C   = (rho1 - rho0) f                                E[C   | past] = 0
    """
    rho1 = (1.0 / b) if a == 1 else 0.0
    rho0 = (1.0 / (1.0 - b)) if a == 0 else 0.0
    psi = (q[1] - q[0]) + rho1 * (r - q[1]) - rho0 * (r - q[0])
    return psi, (rho1 - rho0) * f


def hotpotqa_scores(S, Z, R, j, a, b, r):
    """Scores of a logged HotpotQA stream with f = (1, S, Z)[:r].  The working q
    starts at 0.5 in every cell."""
    n = len(j)
    D, C, y = np.empty(n), np.empty((n, max(r, 1))), np.empty(n)
    q = CellQ(4, default=0.5)
    for i in range(n):
        s, z, ai = S[j[i]], Z[j[i]], int(a[i])
        cell = CellQ.cell(s, z)
        y[i] = float(R[j[i], ai])
        f = np.array([1.0, s, z])[:max(r, 1)]
        D[i], C[i] = hotpotqa_episode(ai, y[i], b[i], q.predict(cell), f)
        q.update(ai, cell, y[i])
    return D, C, y


# ---------------------------------------------------------------------------
# H = 2: MuSiQue path policies
# ---------------------------------------------------------------------------
def policy_scores(P, s, a1, a2, b1, b2, r1, r2, q1, q2, r):
    """DR score, trajectory weight and calibration moments of path policy P on one
    episode, with f_t = (1, S, t)[:r]."""
    rho1 = (a1 == P[0]) / (b1 if a1 == 1 else 1 - b1)
    rho2 = (a2 == P[1]) / (b2 if a2 == 1 else 1 - b2)
    W2 = rho1 * rho2
    psi = q1 + rho1 * (r1 + q2 - q1) + W2 * (r2 - q2)
    C = ((rho1 - 1) * np.array([1.0, s, 0.0]) + rho1 * (rho2 - 1) * np.array([1.0, s, 1.0]))[:r]
    return psi, W2, C


def musique_scores(log, r1, r2, P, Q, r):
    """Contrast quantities of a logged MuSiQue stream for path policies P and Q:
    DR contrast D, moments CP and CQ, trajectory weights WP and WQ, return G."""
    n = len(log["j"])
    qP, qQ = PathQ(P), PathQ(Q)
    D, WP, WQ, G = (np.empty(n) for _ in range(4))
    CP, CQ = np.empty((n, r)), np.empty((n, r))
    for i in range(n):
        j, s, a1, a2, c0 = (int(log[k][i]) for k in ("j", "s", "a1", "a2", "c0"))
        b1, b2 = log["b1"][i], log["b2"][i]
        si = int(s > 0)
        x1, x2 = r1[j, a1], r2[j, a1, a2]
        psiP, WP[i], CP[i] = policy_scores(P, s, a1, a2, b1, b2, x1, x2, qP.q1(si), qP.q2(si, c0), r)
        psiQ, WQ[i], CQ[i] = policy_scores(Q, s, a1, a2, b1, b2, x1, x2, qQ.q1(si), qQ.q2(si, c0), r)
        D[i], G[i] = psiP - psiQ, x1 + x2
        qP.update(si, a1, a2, c0, x1, x2)
        qQ.update(si, a1, a2, c0, x1, x2)
    return D, CP, CQ, WP, WQ, G
