"""X、Y 独立标准正态，P(X² + Y² < c)。只用来核对页面里的手算。"""
from math import exp, pi, sqrt
import random


def exact(c):
    return 1 - exp(-c / 2)


def ring_sum(c, rings=1000):
    """把圆盘切成很多细环，每个环的面积 × 环上的密度，加起来（纸笔推导的离散版）。"""
    R = sqrt(c)
    dr = R / rings
    tot = 0.0
    for i in range(rings):
        r = (i + 0.5) * dr
        tot += 2 * pi * r * dr * exp(-r * r / 2) / (2 * pi)
    return tot


def simulate(c, n=200000, seed=0):
    rng = random.Random(seed)
    return sum(rng.gauss(0, 1) ** 2 + rng.gauss(0, 1) ** 2 < c for _ in range(n)) / n
