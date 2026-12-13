"""骰子的均值、标准差，三颗骰子之和的分布和尾部概率。只用来核对页面里的手算。"""
from fractions import Fraction as F
from itertools import product, permutations
from math import erf, sqrt


def one_die():
    m = F(sum(range(1, 7)), 6)
    v = F(sum(k * k for k in range(1, 7)), 6) - m * m
    return m, v


def sum_dist(n=3):
    counts = {}
    for r in product(range(1, 7), repeat=n):
        counts[sum(r)] = counts.get(sum(r), 0) + 1
    return counts


def tail(s=15, n=3):
    c = sum_dist(n)
    return F(sum(v for k, v in c.items() if k >= s), 6 ** n)


def combos(total=15, n=3):
    """不计顺序的组合，以及每种的排列数。"""
    out = {}
    for r in product(range(1, 7), repeat=n):
        if sum(r) == total:
            key = tuple(sorted(r, reverse=True))
            out[key] = out.get(key, 0) + 1
    return out


def normal_tail(s=15, n=3, cc=True):
    m, v = one_die()
    mu, sd = n * float(m), sqrt(n * float(v))
    z = ((s - 0.5 if cc else s) - mu) / sd
    return 0.5 * (1 - erf(z / sqrt(2))), z
