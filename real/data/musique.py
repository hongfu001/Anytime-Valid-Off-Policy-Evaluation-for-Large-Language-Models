
from __future__ import annotations

import json

import numpy as np

from data.logging_policy import behavior

MODES = {"N": 0, "T": 1}


def node_correct(node, metric):
    if metric == "em":
        return float(bool(node["correct"]))
    if metric == "contains":
        return float(bool(node["contains"]))
    return float(node["f1"] >= 0.5)


def load_pool(path, metric="em", drop_truncated=False):
    """Correctness and tokens of every node: c1/t1 have shape (n, 2) indexed by the hop-1
    mode, c2/t2 have shape (n, 2, 2) indexed by (hop-1 mode, hop-2 mode)."""
    c1, c2, t1, t2, plen = [], [], [], [], []
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            tree = json.loads(line)["tree"]
            s1 = {0: tree["step1"]["nothink"], 1: tree["step1"]["think"]}
            s2 = {(MODES[k[0]], MODES[k[1]]): v for k, v in tree["step2"].items()}
            nodes = list(s1.values()) + list(s2.values())
            if drop_truncated and any(nd.get("finish_reason") == "length" for nd in nodes):
                continue
            c1.append([node_correct(s1[a], metric) for a in (0, 1)])
            t1.append([float(s1[a]["tokens"]) for a in (0, 1)])
            c2.append([[node_correct(s2[(a, b)], metric) for b in (0, 1)] for a in (0, 1)])
            t2.append([[float(s2[(a, b)]["tokens"]) for b in (0, 1)] for a in (0, 1)])
            plen.append(float(s1[0]["prompt_tokens"]))
    plen = np.array(plen)
    S = np.where(plen >= np.median(plen), 1, -1)
    c1, c2, t1, t2 = map(np.array, (c1, c2, t1, t2))
    tscale = float(max(t1.max(), t2.max()))
    return dict(S=S, c1=c1, c2=c2, t1=t1, t2=t2, tscale=tscale, n=len(S))


def channel_rewards(pool, channel):
    """Per-hop rewards r1 (n, 2) and r2 (n, 2, 2), and the reporting unit."""
    if channel == "accuracy":
        return pool["c1"] / 2, pool["c2"] / 2, 1.0
    if channel == "final":
        return np.zeros_like(pool["c1"]), pool["c2"].copy(), 1.0
    T = pool["tscale"]
    return pool["t1"] / (2 * T), pool["t2"] / (2 * T), 2 * T


def path_value(r1, r2, P):
    """Exact value of the deterministic path policy P = (p1, p2) on the pool."""
    return float((r1[:, P[0]] + r2[:, P[0], P[1]]).mean())


def parse_contrast(text):
    """'TT-NN' -> ((1, 1), (0, 0))."""
    p, q = text.split("-")
    return (MODES[p[0]], MODES[p[1]]), (MODES[q[0]], MODES[q[1]])


def replay(pool, rng, n, kappa):
    """Replay n two-hop episodes under the logging policy.

    The logging statistic U uses the per-hop correctness of earlier episodes.
    Returns a dict of arrays: question j, state s, actions a1/a2, behavior
    probabilities b1/b2 of action 1 and the first-hop correctness c0.
    """
    S, c1, c2 = pool["S"], pool["c1"], pool["c2"]
    log = {k: np.empty(n, int) for k in ("j", "s", "a1", "a2", "c0")}
    log.update(b1=np.empty(n), b2=np.empty(n))
    total = 0.0
    for i in range(n):
        j = rng.integers(pool["n"])
        s = S[j]
        U = 0.0 if i == 0 else 2 * total / (2 * i) - 1
        b1 = behavior(s, 0.0, 0, U, kappa)
        a1 = int(rng.random() < b1)
        c0 = int(c1[j, a1])
        b2 = behavior(s, c0, 1, U, kappa)
        a2 = int(rng.random() < b2)
        total += c1[j, a1] + c2[j, a1, a2]
        for k, v in (("j", j), ("s", s), ("a1", a1), ("a2", a2), ("c0", c0), ("b1", b1), ("b2", b2)):
            log[k][i] = v
    return log
