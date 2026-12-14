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


def exact3(c):
    """三个独立标准正态：P(X² + Y² + Z² < c) = 2Φ(√c) − 1 − √(2c/π) e^{−c/2}。"""
    from math import erf
    return erf(sqrt(c / 2)) - sqrt(2 * c / pi) * exp(-c / 2)


def simulate3(c, n=200000, seed=0):
    rng = random.Random(seed)
    return sum(rng.gauss(0, 1) ** 2 + rng.gauss(0, 1) ** 2 + rng.gauss(0, 1) ** 2 < c for _ in range(n)) / n


def box_muller(n=100000, seed=0):
    """用两个均匀数生成两个标准正态，返回 (样本均值, 样本方差, P(X² + Y² < 1) 的频率)。"""
    from math import cos, log, sin
    rng = random.Random(seed)
    xs, inside = [], 0
    for _ in range(n):
        u1, u2 = 1 - rng.random(), rng.random()
        R, th = sqrt(-2 * log(u1)), 2 * pi * u2
        x, y = R * cos(th), R * sin(th)
        xs.append(x)
        inside += x * x + y * y < 1
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, v, inside / n
