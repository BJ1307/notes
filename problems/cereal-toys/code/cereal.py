"""麦片盒里的玩具（第 155 题）：5 种玩具等可能，买 7 盒，平均能集到几种不同的玩具。
纸笔做法：对每种玩具问“它有没有出现”，期望 = 5 × (1 − (4/5)^7)。这里的代码只用来核对。"""
from fractions import Fraction as F
from itertools import product
from math import comb, exp, log
import random


def expected_distinct(m=5, n=7):
    """m 种玩具、买 n 盒时不同玩具数的期望：m (1 − (1 − 1/m)^n)。"""
    return m * (1 - (1 - F(1, m)) ** n)


def stirling2(n, k):
    """第二类斯特林数 S(n, k)：把 n 个不同的盒子分成 k 个非空组的方法数。递推 S(n,k) = k S(n−1,k) + S(n−1,k−1)。"""
    S = [[0] * (k + 1) for _ in range(n + 1)]
    S[0][0] = 1
    for i in range(1, n + 1):
        for j in range(1, k + 1):
            S[i][j] = j * S[i - 1][j] + S[i - 1][j - 1]
    return S[n][k]


def distribution(m=5, n=7):
    """不同玩具数 D 的分布：P(D = k) = C(m, k) · k! · S(n, k) / m^n。"""
    from math import factorial
    return {k: F(comb(m, k) * factorial(k) * stirling2(n, k), m ** n) for k in range(1, min(m, n) + 1)}


def brute(m=5, n=7):
    """把 m^n 种结果全部列出来数（5^7 = 78125 种）。"""
    tot = 0
    for boxes in product(range(m), repeat=n):
        tot += len(set(boxes))
    return F(tot, m ** n)


def approx_exp(m=5, n=7):
    """粗略近似：(1 − 1/m)^n ≈ e^{−n/m}。"""
    return m * (1 - exp(-n / m))


def approx_log(m=5, n=7):
    """更好的近似：ln(1 − x) ≈ −x − x²/2 − x³/3。"""
    x = 1 / m
    return m * (1 - exp(n * (-x - x * x / 2 - x ** 3 / 3)))


def boxes_for_all(m=5):
    """集齐全部 m 种平均要买几盒：m (1 + 1/2 + … + 1/m)。"""
    return m * sum(F(1, k) for k in range(1, m + 1))


def simulate(m=5, n=7, trials=200_000, seed=1):
    rng = random.Random(seed)
    return sum(len({rng.randrange(m) for _ in range(n)}) for _ in range(trials)) / trials


# ---------- 拓展 ----------

def expected_distinct_weighted(p, n=7):
    """拓展 1：玩具 j 出现的概率是 p[j]（加起来为 1）。期望 = Σ (1 − (1 − p_j)^n)。"""
    return sum(1 - (1 - pj) ** n for pj in p)


def brute_weighted(p, n=7):
    """枚举所有 m^n 种结果，按概率加权数不同的种数。"""
    tot = F(0)
    for boxes in product(range(len(p)), repeat=n):
        pr = F(1)
        for b in boxes:
            pr *= p[b]
        tot += pr * len(set(boxes))
    return tot


def collect_all_moments(m=5):
    """拓展 2：集齐 m 种要买的盒数 = 各阶段几何分布之和。阶段 i（已有 i 种）成功概率 (m − i)/m，
    均值 1/p、方差 (1 − p)/p²，各阶段独立。返回 (均值, 方差)。"""
    mean = var = F(0)
    for i in range(m):
        p = F(m - i, m)
        mean += 1 / p
        var += (1 - p) / p ** 2
    return mean, var


def collect_all_dist(m=5, nmax=200):
    """集齐所需盒数的精确分布：P(T ≤ n) = P(n 盒集齐 m 种)，用容斥。返回 {n: P(T = n)}。"""
    def full(n):
        return sum((-1) ** j * comb(m, j) * (1 - F(j, m)) ** n for j in range(m + 1))
    out, prev = {}, F(0)
    for n in range(m, nmax + 1):
        c = full(n)
        out[n] = c - prev
        prev = c
    return out
