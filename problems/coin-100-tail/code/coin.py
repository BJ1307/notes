"""第 39 题：抛 100 枚公平硬币，正面多于 60 个（至少 61 个）的概率。

- exact          ：精确值，用整数算 Σ C(n, k) / 2^n（Python 的整数没有上限）
- normal         ：正态近似，带或不带连续性修正
- chernoff / hoeffding：指数上界
- simulate       ：模拟
"""
from fractions import Fraction
from math import comb, erfc, exp, log, pi, sqrt

import numpy as np


def exact(n=100, k_min=61):
    """P(X ≥ k_min)，X ~ Binomial(n, 1/2)，返回 Fraction（精确的分数）。"""
    return Fraction(sum(comb(n, k) for k in range(k_min, n + 1)), 2 ** n)


def pmf(n, k):
    return comb(n, k) / 2 ** n


def phi_tail(z):
    """标准正态的右尾 P(Z > z) = erfc(z/√2)/2。"""
    return 0.5 * erfc(z / sqrt(2))


def normal(n=100, k_min=61, cc=True):
    """正态近似：均值 n/2，标准差 √n/2。连续性修正：P(X ≥ k) ≈ P(Z > (k − 0.5 − n/2)/σ)。"""
    mu, sd = n / 2, sqrt(n) / 2
    edge = k_min - 0.5 if cc else k_min
    return phi_tail((edge - mu) / sd)


def chernoff(n=100, k_min=61):
    """P(X ≥ an) ≤ exp(−n·KL(a ‖ 1/2))，a = k_min/n。"""
    a = k_min / n
    kl = a * log(2 * a) + (1 - a) * log(2 * (1 - a))
    return exp(-n * kl)


def hoeffding(n=100, k_min=61):
    """P(X − n/2 ≥ t) ≤ exp(−2t²/n)。"""
    t = k_min - n / 2
    return exp(-2 * t * t / n)


def simulate(n=100, k_min=61, trials=1_000_000, seed=0):
    rng = np.random.default_rng(seed)
    heads = rng.binomial(n, 0.5, size=trials)
    return float(np.mean(heads >= k_min))


def central_term(n):
    """P(X = n/2) 的精确值和斯特林近似 √(2/(πn))。"""
    return pmf(n, n // 2), sqrt(2 / (pi * n))


def ratio_walk(n=100, k_from=61):
    """心算技巧：从 P(X = k) 出发，P(X = k+1)/P(X = k) = (n−k)/(k+1)，依次乘下去。"""
    p = pmf(n, k_from)
    rows = []
    for k in range(k_from, k_from + 8):
        rows.append((k, p))
        p *= (n - k) / (k + 1)
    return rows
