"""三个独立的 U[0, 3] 的中位数落在 [1, 2] 的概率（第 198 题）。
纸笔结论：每个数落在低、中、高三段的概率各 1/3，27 种等可能的组合里中位数在中段的有 13 种：13/27 ≈ 0.481。
也可以写成 1 − 2 × P(至少两个在低段) = 1 − 2 × 7/27。代码只用来核对。"""
from fractions import Fraction as F
from itertools import product
from math import comb
import random


def patterns():
    """27 种“低 L / 中 M / 高 H”组合，返回中位数在中段的那些。"""
    good = []
    for p in product("LMH", repeat=3):
        if p.count("L") <= 1 and p.count("H") <= 1:
            good.append("".join(p))
    return good


def prob_median_in(n=3, a=1, b=2, L=3):
    """n（奇数）个独立 U[0, L] 的中位数落在 [a, b]：1 − P(至少 (n+1)/2 个 < a) − P(至少 (n+1)/2 个 > b)。"""
    k = (n + 1) // 2
    lo, hi = F(a, L), F(L - b, L)

    def at_least(q):
        return sum(comb(n, j) * q ** j * (1 - q) ** (n - j) for j in range(k, n + 1))

    return 1 - at_least(lo) - at_least(hi)


def prob_mean_in():
    """对比：三个数的平均在 [1, 2]，即三个 U[0,1] 之和在 [1, 2]：Irwin–Hall 给 2/3。"""
    return F(2, 3)


def simulate(trials=200000, seed=1):
    rng = random.Random(seed)
    hit = 0
    for _ in range(trials):
        m = sorted(rng.uniform(0, 3) for _ in range(3))[1]
        hit += 1 <= m <= 2
    return hit / trials


# ---------- 拓展 ----------

def normal_approx(n, a=1, b=2, L=3):
    """拓展 1：n 个数的中位数近似服从正态，均值 L/2、标准差 L/(2√n)。返回落在 [a, b] 的近似概率。"""
    from math import erf, sqrt
    sd = L / (2 * sqrt(n))
    Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
    return Phi((b - L / 2) / sd) - Phi((a - L / 2) / sd)


def order_stat_in(k, n=3, a=1, b=2, L=3):
    """拓展 2：第 k 小的数落在 [a, b] 的概率 = P(至少 k 个 ≤ b) − P(至少 k 个 < a)。"""
    def at_least(q):
        return sum(comb(n, j) * q ** j * (1 - q) ** (n - j) for j in range(k, n + 1))
    return at_least(F(b, L)) - at_least(F(a, L))
