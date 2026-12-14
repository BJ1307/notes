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


# ---------- 拓展 ----------

def sample_shape(shape, m, rng):
    """在桌面形状里均匀取 m 个点（numpy 数组，形状 (m, 2)），桌面的重心在原点。
    square：边长 2 的正方形；triangle：重心在原点的正三角形；semidisk：半圆盘（重心在原点）。"""
    import numpy as np
    if shape == "square":
        return rng.uniform(-1, 1, size=(m, 2))
    if shape == "triangle":
        A = np.array([0.0, 1.0]); B = np.array([-np.sqrt(3) / 2, -0.5]); C = np.array([np.sqrt(3) / 2, -0.5])
        u, v = rng.random(m), rng.random(m)
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        return A + u[:, None] * (B - A) + v[:, None] * (C - A)          # 重心 (A + B + C)/3 = 原点
    if shape == "semidisk":
        th = rng.uniform(0, np.pi, m); r = np.sqrt(rng.random(m))
        pts = np.stack([r * np.cos(th), r * np.sin(th)], axis=1)
        pts[:, 1] -= 4 / (3 * np.pi)                                    # 半圆盘的重心在直径上方 4/(3π)
        return pts
    raise ValueError(shape)


def stand_prob_shape(shape, trials=2_000_000, seed=5):
    """拓展：三条腿在桌面形状里均匀，重心落在三角形里的频率（向量化模拟）。"""
    import numpy as np
    rng = np.random.default_rng(seed)
    P = [sample_shape(shape, trials, rng) for _ in range(3)]
    # 原点在三角形 P0 P1 P2 里 ⇔ 三个叉积 cross(Pi, Pj) 同号（按顺序 01、12、20）
    def cross(a, b):
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    c1, c2, c3 = cross(P[0], P[1]), cross(P[1], P[2]), cross(P[2], P[0])
    inside = ((c1 > 0) & (c2 > 0) & (c3 > 0)) | ((c1 < 0) & (c2 < 0) & (c3 < 0))
    return float(inside.mean())


def sign_patterns(pts):
    """拓展 1 的手算论证：对 3 个点各自取正负号（8 种），数凸包包住原点的有几种。"""
    from itertools import product
    cnt = 0
    for s in product((1, -1), repeat=len(pts)):
        q = [(si * x, si * y) for si, (x, y) in zip(s, pts)]
        cnt += contains_center(q)
    return cnt
