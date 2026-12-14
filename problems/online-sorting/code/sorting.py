"""n 个空格，依次抽 U(0,1) 的数，每抽一个必须马上放进一个空格；最后从左到右递增才算赢。

关键事实：放下第一个数 x（放在第 k 格）以后，左边 k − 1 格只能放 (0, x) 里的数，右边 n − k 格只能放 (x, 1) 里的数。
以后的 n − 1 个数里，正好 k − 1 个落在左边、n − k 个落在右边的概率是二项概率；落进去以后，每一边都是一个缩小了的同样的游戏，
而且两边互不影响。所以
    P_n = ∫₀¹ max_k C(n−1, k−1) x^{k−1} (1−x)^{n−k} P_{k−1} P_{n−k} dx,   P_0 = P_1 = 1。
更一般地，局面是几段“空格数 m_i、区间长度 L_i”，赢的概率 = 多项式系数 × Π L_i^{m_i} P_{m_i}。
"""
from fractions import Fraction as F
from math import comb, factorial

import numpy as np


def value(gaps, P):
    """局面的获胜概率：gaps = [(空格数 m, 区间长度 L)]，P = [P_0, P_1, ...]。"""
    M = sum(m for m, _ in gaps)
    v = factorial(M)
    for m, L in gaps:
        v *= L ** m * P[m] / factorial(m)
    return v


def win_probs(nmax=30, grid=200001):
    """数值积分算 P_0..P_nmax，以及每个 n 的切换点（第一个数放第 k 格的区间）。"""
    x = np.linspace(0, 1, grid)
    P = [1.0, 1.0]
    cuts = {1: [(0.0, 1.0, 1)]}
    for n in range(2, nmax + 1):
        vals = np.array([comb(n - 1, k - 1) * x ** (k - 1) * (1 - x) ** (n - k) * P[k - 1] * P[n - k] for k in range(1, n + 1)])
        best = vals.max(0)
        P.append(float(np.trapezoid(best, x)))
        arg = vals.argmax(0)
        segs, start = [], 0
        for i in range(1, grid):
            if arg[i] != arg[i - 1]:
                segs.append((x[start], x[i], int(arg[start]) + 1)); start = i
        segs.append((x[start], 1.0, int(arg[start]) + 1))
        cuts[n] = segs
    return P, cuts


def exact_p3():
    """n = 3 的精确值：x < 3/11 放第 1 格，3/11 到 8/11 放中间，x > 8/11 放第 3 格。"""
    a = F(3, 11)
    left = F(1, 4) * (1 - (1 - a) ** 3)                     # ∫₀^a (3/4)(1 − x)² dx
    mid = (F(1, 4) - F(1, 12)) - (a ** 2 - F(2, 3) * a ** 3)  # ∫_a^{1/2} 2x(1 − x) dx
    return 2 * (left + mid)


def simulate(n, P, games=200000, seed=1):
    """按最优规则玩：每抽到一个数，在它能放的那一段里，选让局面获胜概率最大的格子。返回获胜比例。"""
    rng = np.random.default_rng(seed)
    wins = 0
    for _ in range(games):
        slots = [None] * n
        ok = True
        for _ in range(n):
            u = rng.random()
            # 找 u 所在的那一段：左右最近的已放的数
            lo_i, hi_i = -1, n
            for i in range(n):
                if slots[i] is not None and slots[i] < u:
                    lo_i = i
            for i in range(n - 1, -1, -1):
                if slots[i] is not None and slots[i] > u:
                    hi_i = i
            if lo_i >= hi_i or hi_i - lo_i - 1 == 0:
                ok = False; break
            lo = slots[lo_i] if lo_i >= 0 else 0.0
            hi = slots[hi_i] if hi_i < n else 1.0
            m = hi_i - lo_i - 1
            best, arg = -1, None
            for j in range(m):                                  # 放在这一段的第 j 个空格
                v = value([(j, u - lo), (m - 1 - j, hi - u)], P)
                if v > best:
                    best, arg = v, lo_i + 1 + j
            slots[arg] = u
        wins += ok
    return wins / games


def _poly_int(k, n, a, b):
    """∫_a^b x^{k−1} (1−x)^{n−k} dx，精确（展开 (1−x)^{n−k}）。"""
    tot = F(0)
    for j in range(n - k + 1):
        c = comb(n - k, j) * (-1) ** j
        e = k - 1 + j + 1
        tot += F(c, e) * (b ** e - a ** e)
    return tot


def exact_probs(nmax=7):
    """精确的有理数 P_0..P_nmax，以及每个 n 的切换点。相邻两个选择 k、k + 1 的比是 x/(1 − x) 的一次式，所以切换点是有理数。"""
    P = [F(1), F(1)]
    cuts = {}
    for n in range(2, nmax + 1):
        coef = [comb(n - 1, k - 1) * P[k - 1] * P[n - k] for k in range(1, n + 1)]
        # 第 k 格和第 k + 1 格一样好的 x：coef_k (1 − x) = coef_{k+1} x
        t = [F(0)] + [coef[k] / (coef[k] + coef[k + 1]) for k in range(n - 1)] + [F(1)]
        assert all(t[i] <= t[i + 1] for i in range(n)), "切换点应该递增"
        P.append(sum(coef[k - 1] * _poly_int(k, n, t[k - 1], t[k]) for k in range(1, n + 1)))
        cuts[n] = t
    return P, cuts


def position_gaps(n, filled):
    """filled = {格子编号(1..n): 数}。返回 [(空格数 m, 区间长度 L, 左端点, 右端点, 第一个空格编号)]。"""
    pts = [(0, 0.0)] + sorted(filled.items()) + [(n + 1, 1.0)]
    out = []
    for (s0, v0), (s1, v1) in zip(pts, pts[1:]):
        if s1 - s0 > 1:
            out.append((s1 - s0 - 1, v1 - v0, v0, v1, s0 + 1))
    return out


def options(n, filled, x, P):
    """新数 x 来了：所有合法的格子，以及放下以后局面的获胜概率。没有合法格子时返回空列表（输了）。"""
    res = []
    for m, L, a, b, first in position_gaps(n, filled):
        if a < x < b:
            for s in range(first, first + m):
                nf = dict(filled)
                nf[s] = x
                res.append((s, value([(g[0], g[1]) for g in position_gaps(n, nf)], P)))
    return res


def walkthrough(n, draws, P):
    """按最优一步一步放，返回每一步的 (数, 各选项的值, 选的格子, 放完以后的获胜概率)。"""
    filled, rows = {}, []
    for x in draws:
        opts = options(n, filled, x, P)
        if not opts:
            rows.append((x, [], None, 0.0))
            break
        s, v = max(opts, key=lambda t: t[1])
        filled[s] = x
        rows.append((x, opts, s, v))
    return rows


# ---------- 拓展 ----------

def _place(slots, u, n, rule, P):
    """把 u 放进它所在那一段；rule = 'opt'（最优）或 'prop'（按比例）。放不下返回 False。"""
    lo_i, hi_i = -1, n
    for i in range(n):
        if slots[i] is not None and slots[i] < u:
            lo_i = i
    for i in range(n - 1, -1, -1):
        if slots[i] is not None and slots[i] > u:
            hi_i = i
    m = hi_i - lo_i - 1
    if lo_i >= hi_i or m == 0:
        return False
    lo = slots[lo_i] if lo_i >= 0 else 0.0
    hi = slots[hi_i] if hi_i < n else 1.0
    if rule == "prop":
        j = min(int((u - lo) / (hi - lo) * m), m - 1)        # 按在这一段里的相对位置放
    else:
        j = max(range(m), key=lambda t: value([(t, u - lo), (m - 1 - t, hi - u)], P))
    slots[lo_i + 1 + j] = u
    return True


def simulate_rule(n, P, rule="prop", games=200000, seed=3, sampler=None, cdf=None):
    """拓展 1、2：按某个规则玩 games 局，返回获胜比例。sampler/cdf 给定时，数从别的分布抽，先用分布函数变成均匀数再决定。"""
    rng = np.random.default_rng(seed)
    wins = 0
    for _ in range(games):
        slots = [None] * n
        ok = True
        for _ in range(n):
            if sampler is None:
                u = rng.random()
            else:
                u = cdf(sampler(rng))
            if not _place(slots, u, n, rule, P):
                ok = False
                break
        wins += ok
    return wins / games


def prop_exact_3():
    """拓展 1：n = 3 时按比例放的精确获胜概率：x < 1/3 放第 1 格、1/3 到 2/3 放中间、x > 2/3 放第 3 格。
    2 × [∫_0^{1/3} (3/4)(1 − x)² dx + ∫_{1/3}^{1/2} 2x(1 − x) dx] = 83/162。"""
    a = F(1, 3)
    left = F(3, 4) * (1 - (1 - a) ** 3) / 3
    mid = (F(1, 4) - F(2, 3) * F(1, 8)) - (a ** 2 - F(2, 3) * a ** 3)
    return 2 * (left + mid)
