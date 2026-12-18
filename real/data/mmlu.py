
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from data.logging_policy import behavior

# MMLU subjects in the STEM category of Hendrycks et al. (2021)
STEM = {
    "abstract_algebra", "anatomy", "astronomy", "college_biology", "college_chemistry",
    "college_computer_science", "college_mathematics", "college_physics",
    "computer_security", "conceptual_physics", "electrical_engineering",
    "elementary_mathematics", "high_school_biology", "high_school_chemistry",
    "high_school_computer_science", "high_school_mathematics", "high_school_physics",
    "high_school_statistics", "machine_learning",
}


def load_pool(path, tmax=None, drop_nothink_truncated=True):
    """Return (S, Z, rewards, tmax); rewards[outcome] has columns (non-thinking, thinking)."""
    rows = [json.loads(line) for line in open(path) if line.strip()]
    df = pd.DataFrame(rows)
    if drop_nothink_truncated and "nothink_finish_reason" in df:
        df = df[df["nothink_finish_reason"] != "length"].reset_index(drop=True)
    need = {"subject", "think_correct", "nothink_correct", "think_tokens",
            "nothink_tokens", "prompt_tokens"}
    missing = need - set(df.columns)
    if missing:
        raise KeyError(f"Missing fields in {path}: {sorted(missing)}")
    med = df["prompt_tokens"].median()
    S = np.where(df["prompt_tokens"] >= med, 1, -1)
    Z = np.where(df["subject"].isin(STEM), 1, -1)
    if tmax is None:
        tmax = float(max(df["think_tokens"].max(), df["nothink_tokens"].max()))
    rewards = {
        "accuracy": np.column_stack([df["nothink_correct"].astype(float),
                                     df["think_correct"].astype(float)]),
        "tokens": np.column_stack([df["nothink_tokens"], df["think_tokens"]]) / tmax,
    }
    if rewards["tokens"].max() > 1:
        raise ValueError("--tmax is smaller than the largest token count in the pool")
    return S, Z, rewards, tmax


def replay(S, acc, rng, n, kappa):
    """Replay n episodes: each draws a question with replacement from the pool, the
    logging policy picks a mode, and only that mode's outcome is revealed.

    The logging policy is driven by accuracy for every outcome, so the accuracy and
    token analyses use the same logged episodes.  Returns (question index j,
    logged action a, behavior probability b of action 1).
    """
    j_all, a_all, b_all = np.empty(n, int), np.empty(n, int), np.empty(n)
    acc_total = 0.0
    for i in range(n):
        j = rng.integers(len(S))
        U = 0.0 if i == 0 else 2 * acc_total / i - 1
        b1 = behavior(S[j], 0.0, 0, U, kappa)
        a = int(rng.random() < b1)
        acc_total += acc[j, a]
        j_all[i], a_all[i], b_all[i] = j, a, b1
    return j_all, a_all, b_all
