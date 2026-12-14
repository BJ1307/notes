"""两排购物车：每个顾客随机选一排推走一辆，再放回某一排。只用来核对页面里的手算。"""
from fractions import Fraction as F
import random


def expected_time(A, B, lazy=False):
    """A 排有 A 辆、B 排有 B 辆。放回对面（lazy=False）或随机一排（lazy=True），期望多少个顾客后某一排空了。

    解线性方程 E_k = 1 + (1/2)(E_{k−1} + E_{k+1})（放回对面），或 E_k = 1 + (1/2)E_k + (1/4)(E_{k−1} + E_{k+1})（随机放回），
    E_0 = E_N = 0。返回精确分数。
    """
    N = A + B
    # 用 d_k = E_k − E_{k−1} 的递推：放回对面时 d_{k+1} = d_k − 2；随机放回时 d_{k+1} = d_k − 4
    step = 4 if lazy else 2
    # E_k = k d_1 − step × k(k−1)/2，E_N = 0 ⇒ d_1 = step (N − 1)/2
    d1 = F(step * (N - 1), 2)
    k = A
    return k * d1 - F(step * k * (k - 1), 2)


def ehrenfest_time(N=20, start=10):
    """另一种理解：每个顾客从全部 N 辆里随机推一辆（多的那排更容易被推），放回对面。到某一排空的期望（精确）。"""
    # 解 (N + 1) 个线性方程，E_0 = E_N = 0
    import numpy as np
    from fractions import Fraction as Fr
    n = N - 1
    M = [[Fr(0)] * n for _ in range(n)]
    rhs = [Fr(1)] * n
    for i in range(n):
        k = i + 1
        M[i][i] = Fr(1)
        if k - 1 >= 1:
            M[i][i - 1] = -Fr(k, N)          # 推走 A 排的一辆，A 少一辆
        if k + 1 <= N - 1:
            M[i][i + 1] = -Fr(N - k, N)
    for i in range(n):                         # 高斯消元（三对角）
        for j in range(i + 1, min(i + 2, n)):
            if M[j][i] != 0:
                f = M[j][i] / M[i][i]
                for c in range(i, min(i + 3, n)):
                    M[j][c] -= f * M[i][c]
                rhs[j] -= f * rhs[i]
    E = [Fr(0)] * n
    for i in range(n - 1, -1, -1):
        s = rhs[i] - sum(M[i][c] * E[c] for c in range(i + 1, min(i + 3, n)))
        E[i] = s / M[i][i]
    return E[start - 1]


def simulate(A, B, lazy=False, games=20000, seed=0):
    rng = random.Random(seed)
    tot = 0
    for _ in range(games):
        a, b, t = A, B, 0
        while a > 0 and b > 0:
            t += 1
            take_a = rng.random() < 0.5
            back_a = (not take_a) if not lazy else (rng.random() < 0.5)
            a += (-1 if take_a else 0) + (1 if back_a else 0)
            b = A + B - a
        tot += t
    return tot / games


def momentary_time(A, B):
    """随机放回，但"推走的那一刻某排没车"就算空（不等放回）。精确解线性方程。"""
    N = A + B
    n = N - 1
    M = [[F(0)] * n for _ in range(n)]
    rhs = [F(1)] * n
    for i in range(n):
        k = i + 1
        M[i][i] += 1
        if k > 1:                       # 从第一排推（1/2）：放回原排不变（1/4），放到第二排少一辆（1/4）
            M[i][i] -= F(1, 4)
            M[i][i - 1] -= F(1, 4)
        if N - k > 1:                   # 从第二排推（1/2）
            M[i][i] -= F(1, 4)
            if k + 1 <= N - 1:
                M[i][i + 1] -= F(1, 4)
    for c in range(n):                  # 高斯消元
        piv = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[piv] = M[piv], M[c]
        rhs[c], rhs[piv] = rhs[piv], rhs[c]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c] / M[c][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
                rhs[r] -= f * rhs[c]
    return rhs[A - 1] / M[A - 1][A - 1]
