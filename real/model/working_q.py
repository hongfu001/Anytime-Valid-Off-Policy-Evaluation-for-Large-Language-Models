
from __future__ import annotations

import numpy as np


class CellQ:
    """q_a(cell) for H = 1: mean reward of arm a in the cell over earlier episodes,
    `default` until the cell has data.  Cells: (S, Z) -> index 2 * 1{S > 0} + 1{Z > 0}."""

    def __init__(self, n_cells=4, default=0.0):
        self.sum, self.cnt = np.zeros((2, n_cells)), np.zeros((2, n_cells))
        self.default = default

    @staticmethod
    def cell(s, z):
        return int(s > 0) * 2 + int(z > 0)

    def predict(self, cell):
        """(q_0(cell), q_1(cell))."""
        cnt = self.cnt[:, cell]
        return np.where(cnt > 0, self.sum[:, cell] / np.maximum(cnt, 1), self.default)

    def update(self, a, cell, y):
        self.sum[a, cell] += y
        self.cnt[a, cell] += 1


class PathQ:
    """q for one deterministic path policy P = (p1, p2) with H = 2:
    q_2^P(S, C_0) from earlier episodes that followed P, and
    q_1^P(S) = E[R_0 + q_2^P(S, C_0) | S, A_0 = p1]."""

    def __init__(self, P):
        self.P = P
        self.sum2, self.cnt2 = np.zeros((2, 2)), np.zeros((2, 2))      # [S, C_0]
        self.sum1, self.cnt1 = np.zeros(2), np.zeros(2)                # [S]
        self.cntc = np.zeros((2, 2))                                   # [S, C_0] given A_0 = p1

    def q2(self, si, c0):
        n = self.cnt2[si, c0]
        return self.sum2[si, c0] / n if n > 0 else 0.0

    def q1(self, si):
        n = self.cnt1[si]
        if n == 0:
            return 0.0
        return self.sum1[si] / n + sum(self.cntc[si, c] / n * self.q2(si, c) for c in (0, 1))

    def update(self, si, a1, a2, c0, r1, r2):
        if a1 == self.P[0]:
            self.sum1[si] += r1
            self.cnt1[si] += 1
            self.cntc[si, c0] += 1
            if a2 == self.P[1]:
                self.sum2[si, c0] += r2
                self.cnt2[si, c0] += 1
