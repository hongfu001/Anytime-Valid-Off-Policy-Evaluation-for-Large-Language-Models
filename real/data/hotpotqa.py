
from __future__ import annotations

import json

import numpy as np

from data.logging_policy import behavior

REQUIRED = ("question", "standard_em", "adaptive_em")


def load_pool(path):
    """Return (S, Z, R, truth); R[:, 0] standard RAG, R[:, 1] IRCoT."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"empty file: {path}")
    missing = [k for k in REQUIRED if k not in rows[0]]
    if missing:
        raise SystemExit(f"{path} lacks {missing}: the paired file with both strategies' "
                         "outcome on every question is required")
    nwords = np.array([len(str(r["question"]).split()) for r in rows], float)
    med = float(np.median(nwords))
    S = np.where(nwords >= med, 1.0, -1.0)
    Z = np.where(np.array([r.get("type") for r in rows]) == "comparison", 1.0, -1.0)
    R = np.column_stack([[float(r["standard_em"]) for r in rows],
                         [float(r["adaptive_em"]) for r in rows]])
    if R.min() < 0 or R.max() > 1:
        raise SystemExit("rewards must lie in [0, 1]")
    truth = float(R[:, 1].mean() - R[:, 0].mean())
    return S, Z, R, truth


def replay(S, R, rng, n, kappa):
    """Replay n episodes: question drawn uniformly with replacement, logged action from
    the adaptive logging policy, only the chosen strategy's outcome revealed.
    Returns (question index j, logged action a, behavior probability b of action 1)."""
    idx_all = rng.integers(0, len(S), size=n)
    unif_all = rng.random(n)
    a_all, b_all = np.empty(n, int), np.empty(n)
    reward_sum, reward_n = 0.0, 0
    for i in range(n):
        j = idx_all[i]
        U = 0.0 if reward_n == 0 else 2.0 * reward_sum / reward_n - 1.0
        b = behavior(S[j], 0.0, 0, U, kappa)
        a = 1 if unif_all[i] < b else 0
        reward_sum += float(R[j, a])
        reward_n += 1
        a_all[i], b_all[i] = a, b
    return idx_all, a_all, b_all
