"""k 个三明治平分给 n 个人，每块都要严格大于 1/n。只用来核对页面里的手算。"""
from fractions import Fraction as F
from math import gcd
import numpy as np


def rule(n, k):
    """页面给出的答案：什么时候能做到。"""
    if n < 2 or k < 2:
        return False
    if (n == 2 and k % 2 == 1) or (k == 2 and n % 2 == 1):
        return False
    if {n, k} == {3, 4}:
        return False
    return True


def max_min_piece(n, k, time_limit=60):
    """混合整数规划：最大化最小的一块（数值解）。x[i][j] 是第 i 个三明治给第 j 个人的量。"""
    from scipy.optimize import milp, LinearConstraint, Bounds
    nx = k * n
    nv = 2 * nx + 1                      # x、y（是否有这一块）、t
    c = np.zeros(nv); c[-1] = -1.0       # 最大化 t
    A, lo, hi = [], [], []
    for i in range(k):                   # 每个三明治分完
        row = np.zeros(nv); row[i * n:(i + 1) * n] = 1; A.append(row); lo.append(1); hi.append(1)
    for j in range(n):                   # 每人拿到 k/n
        row = np.zeros(nv); row[[i * n + j for i in range(k)]] = 1; A.append(row); lo.append(k / n); hi.append(k / n)
    for p in range(nx):
        row = np.zeros(nv); row[p] = 1; row[nx + p] = -1; A.append(row); lo.append(-np.inf); hi.append(0)        # x ≤ y
        row = np.zeros(nv); row[p] = 1; row[nx + p] = -1; row[-1] = -1; A.append(row); lo.append(-1); hi.append(np.inf)  # x ≥ t − (1 − y)
    integrality = np.r_[np.zeros(nx), np.ones(nx), 0]
    res = milp(c, constraints=LinearConstraint(np.array(A), lo, hi), integrality=integrality,
               bounds=Bounds(np.zeros(nv), np.ones(nv)), options={"time_limit": time_limit})
    x = res.x[:nx].reshape(k, n)
    return res.x[-1], x


def check(division, n, k):
    """division: 每个三明治的 [(人, 大小), ...]。核对分完、每人 k/n、每块 > 1/n。"""
    got = [F(0)] * n
    pieces = []
    for parts in division:
        assert sum(sz for _, sz in parts) == 1
        for who, sz in parts:
            got[who] += sz
            pieces.append(sz)
    return all(g == F(k, n) for g in got) and min(pieces) > F(1, n), min(pieces)


# 页面里手算的几个分法（人从 0 开始编号）
D_3_5 = [[(2, F(5, 12)), (0, F(7, 12))], [(2, F(5, 12)), (0, F(7, 12))], [(2, F(5, 12)), (1, F(7, 12))],
         [(2, F(5, 12)), (1, F(7, 12))], [(0, F(1, 2)), (1, F(1, 2))]]
D_5_3 = [[(0, F(1, 4)), (1, F(1, 4)), (2, F(1, 4)), (3, F(1, 4))],
         [(0, F(7, 20)), (1, F(7, 20)), (4, F(3, 10))], [(2, F(7, 20)), (3, F(7, 20)), (4, F(3, 10))]]
D_3_7 = [[(0, F(7, 12)), (1, F(5, 12))], [(0, F(7, 12)), (1, F(5, 12))], [(0, F(7, 12)), (2, F(5, 12))],
         [(0, F(7, 12)), (2, F(5, 12))], [(1, F(1, 2)), (2, F(1, 2))], [(1, F(1, 2)), (2, F(1, 2))],
         [(1, F(1, 2)), (2, F(1, 2))]]
D_5_4 = [[(0, F(1, 2)), (1, F(1, 2))], [(0, F(3, 10)), (1, F(3, 10)), (2, F(2, 5))],
         [(2, F(2, 5)), (3, F(3, 10)), (4, F(3, 10))], [(3, F(1, 2)), (4, F(1, 2))]]


def dual(division, n, k):
    """对偶：k 个人分 n 个三明治。第 i 个三明治给第 j 个人的 x，变成第 j 个三明治给第 i 个人的 (n/k)x。"""
    out = [[] for _ in range(n)]
    for i, parts in enumerate(division):
        for j, sz in parts:
            out[j].append((i, F(n, k) * sz))
    return out
