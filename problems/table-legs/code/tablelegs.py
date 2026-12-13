"""随机装三条腿的圆桌（第 223 题）：桌子不倒 ⇔ 三条腿围成的三角形包住圆心（重心在圆心）。
纸笔结论：圆心在三角形里 ⇔ 三个点的方向不在同一个半圆里。三个方向独立均匀：P(都在某个半圆) = 3 × (1/2)² = 3/4，
所以不倒的概率 1/4。在圆周上取点和在整个圆盘里均匀取点，方向的分布一样，答案都是 1/4。n 条腿：1 − n/2^(n−1)。
代码只用来核对。"""
from fractions import Fraction as F
from math import atan2, cos, pi, sin, sqrt
import random


def wendel(n):
    """n 个关于圆心对称分布的点，凸包包含圆心的概率（平面）：1 − n/2^(n−1)。"""
    return 1 - F(n, 2 ** (n - 1))


def contains_center(pts):
    """方向排好序以后，相邻方向的最大夹角 < π ⇔ 凸包包住圆心。"""
    ang = sorted(atan2(y, x) for x, y in pts)
    gaps = [ang[i + 1] - ang[i] for i in range(len(ang) - 1)] + [ang[0] + 2 * pi - ang[-1]]
    return max(gaps) < pi


def simulate(n=3, where="circle", trials=200000, seed=1):
    rng = random.Random(seed)
    hit = 0
    for _ in range(trials):
        pts = []
        for _ in range(n):
            th = rng.uniform(0, 2 * pi)
            r = 1.0 if where == "circle" else sqrt(rng.random())   # 圆盘里均匀：半径要开根号
            pts.append((r * cos(th), r * sin(th)))
        hit += contains_center(pts)
    return hit / trials
