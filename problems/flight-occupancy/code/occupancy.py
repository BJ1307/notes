"""第 29 题：航班上座率在 [0, 1] 上均匀分布。随机挑一位乘客，他所在航班的上座率期望是多少？

答案 2/3。原因：乘客越多的航班，被"随机挑一位乘客"挑中的机会越大（按人数加权，叫"按大小加权的抽样"）。
随机挑一位乘客看到的上座率，分布密度是 x·f(x)/E[X]；期望 = E[X²]/E[X] = E[X] + Var(X)/E[X]。
"""
from fractions import Fraction

import numpy as np


def size_biased_mean(mean, second_moment):
    """按大小加权的平均：E[X²] / E[X]。"""
    return second_moment / mean


def via_variance(mean, var):
    """同一个量的另一种写法：E[X] + Var(X)/E[X]。比普通平均多出 Var/E，只要有波动就一定更大。"""
    return mean + var / mean


def uniform_answer():
    """X ~ U(0, 1)：E[X] = 1/2，E[X²] = 1/3，所以答案是 (1/3)/(1/2) = 2/3。"""
    return Fraction(1, 3) / Fraction(1, 2)


def discrete_answer(C):
    """C 个座位，乘客数 K 在 {0, 1, …, C} 上均匀。随机挑一位乘客，他的航班上座率 K/C 的期望（精确分数）。
    = E[K²] / (C·E[K]) = (2C + 1) / (3C)，C → ∞ 时趋于 2/3。"""
    ks = range(C + 1)
    num = sum(Fraction(k * k) for k in ks)        # Σ k²：每个航班的 k 位乘客，每人看到 k/C
    den = sum(Fraction(k) for k in ks) * C        # Σ k 是乘客总数，再乘 C 把人数换成上座率
    return num / den


def beta_answer(a, b):
    """X ~ Beta(a, b) 时，按大小加权后是 Beta(a + 1, b)，均值 (a + 1)/(a + b + 1)。均匀分布是 a = b = 1。"""
    if isinstance(a, int) and isinstance(b, int):
        return Fraction(a + 1, a + b + 1)          # 整数参数时给出精确分数
    return (a + 1) / (a + b + 1)


def simulate(n_flights=100000, seats=100, seed=0):
    """模拟很多航班：每个航班的乘客数在 0..seats 上均匀抽。返回 (航班平均上座率, 乘客平均上座率, 每个航班的上座率, 乘客数)。

    "乘客平均"的算法：每位乘客记一次他所在航班的上座率，再对所有乘客平均，
    等价于用乘客数做权重的加权平均 Σ k·(k/C) / Σ k。
    """
    rng = np.random.default_rng(seed)
    k = rng.integers(0, seats + 1, n_flights)      # 每个航班的乘客数
    occ = k / seats
    flight_avg = occ.mean()
    passenger_avg = (k * occ).sum() / k.sum()
    return flight_avg, passenger_avg, occ, k


def sample_passengers(occ, k, m=100000, seed=1):
    """真的"随机挑乘客"：先把所有乘客编号，再均匀抽 m 位，返回他们所在航班的上座率。"""
    rng = np.random.default_rng(seed)
    cum = np.cumsum(k)                             # 第 i 个航班的乘客编号是 [cum[i] − k[i], cum[i])
    ids = rng.integers(0, cum[-1], m)              # 均匀抽乘客编号
    flight = np.searchsorted(cum, ids, side="right")
    return occ[flight]


def experienced_cdf(x):
    """乘客看到的上座率的分布函数：密度 2x，所以 P(≤ x) = x²。中位数 1/√2，P(超过一半) = 3/4。"""
    return np.asarray(x, float) ** 2


def with_capacity(cap, occ):
    """飞机大小不同时：乘客数 = 座位数 × 上座率，乘客看到的平均上座率 = Σ cap·occ·occ / Σ cap·occ。"""
    cap, occ = np.asarray(cap, float), np.asarray(occ, float)
    w = cap * occ
    return (w * occ).sum() / w.sum()
