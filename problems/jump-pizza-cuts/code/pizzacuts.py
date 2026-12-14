"""第 353 题：圆形披萨随机切 n 刀，期望块数。"""
from fractions import Fraction

import numpy as np


def chords_endpoints(n, rng):
    """读法 A：每一刀的两个端点在圆周上独立均匀。返回 (n, 2, 2) 的端点坐标。"""
    t = rng.uniform(0, 2 * np.pi, size=(n, 2))
    return np.stack([np.cos(t), np.sin(t)], axis=-1)


def chords_lines(n, rng):
    """读法 B：每一刀是一条随机直线，方向均匀、到圆心的有符号距离在 [-1, 1] 上均匀。返回端点。"""
    th = rng.uniform(0, np.pi, n)
    d = rng.uniform(-1, 1, n)
    u = np.stack([np.cos(th), np.sin(th)], 1)          # 法向
    v = np.stack([-np.sin(th), np.cos(th)], 1)         # 方向
    h = np.sqrt(1 - d ** 2)
    p = u * d[:, None]
    return np.stack([p - v * h[:, None], p + v * h[:, None]], 1)


def crosses(c1, c2):
    """两条线段是否在内部相交（端点不重合的一般位置）。"""
    (a, b), (c, d) = c1, c2
    def orient(p, q, r):
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    return orient(a, b, c) * orient(a, b, d) < 0 and orient(c, d, a) * orient(c, d, b) < 0


def n_intersections(ch):
    n = len(ch)
    return sum(crosses(ch[i], ch[j]) for i in range(n) for j in range(i + 1, n))


def pieces_formula(ch):
    """一般位置下：块数 = 1 + 刀数 + 圆内交点数。"""
    return 1 + len(ch) + n_intersections(ch)


def pieces_raster(ch, m=900):
    """独立的数法：在圆内铺 m×m 个格点，按每个点在每条直线哪一侧编码，不同的编码就是不同的块。
    每一块都是凸的（半平面和圆的交），所以编码相同的点一定在同一块；面积小于一个格子的块可能数漏。"""
    g = (np.arange(m) + 0.5) / m * 2 - 1
    X, Y = np.meshgrid(g, g)
    inside = X ** 2 + Y ** 2 < 1
    P = np.stack([X[inside], Y[inside]], 1)
    code = np.zeros(len(P), dtype=np.int64)
    for k, (a, b) in enumerate(ch):
        s = (b[0] - a[0]) * (P[:, 1] - a[1]) - (b[1] - a[1]) * (P[:, 0] - a[0]) > 0
        code |= s.astype(np.int64) << k
    return len(np.unique(code))


def expected_exact(n, p_cross=Fraction(1, 3)):
    return 1 + n + Fraction(n * (n - 1), 2) * p_cross


def count_crossings_batch(E):
    """E: (trials, n, 2, 2) 的端点。向量化地数每次试验里两两相交的对数。"""
    def orient(p, q, r):
        return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))
    n = E.shape[1]
    tot = np.zeros(E.shape[0], int)
    for i in range(n):
        for j in range(i + 1, n):
            a, b, c, d = E[:, i, 0], E[:, i, 1], E[:, j, 0], E[:, j, 1]
            tot += (orient(a, b, c) * orient(a, b, d) < 0) & (orient(c, d, a) * orient(c, d, b) < 0)
    return tot


def mc_expected(n, model, trials, seed=0):
    """返回 (平均块数, 标准误)。"""
    rng = np.random.default_rng(seed)
    if model == "A":
        t = rng.uniform(0, 2 * np.pi, size=(trials, n, 2))
        E = np.stack([np.cos(t), np.sin(t)], -1)
    else:
        E = np.stack([chords_lines(n, rng) for _ in range(trials)])
    pc = 1 + n + count_crossings_batch(E)
    return float(pc.mean()), float(pc.std(ddof=1) / np.sqrt(trials))


def mc_cross_prob(model, trials=200_000, seed=1):
    rng = np.random.default_rng(seed)
    f = chords_endpoints if model == "A" else chords_lines
    hits = 0
    for _ in range(trials):
        ch = f(2, rng)
        hits += crosses(ch[0], ch[1])
    return hits / trials


def raster_agreement(n, trials=100, seed=2, m=900, m_fine=3000):
    """读法 A 下随机切 n 刀，比较“1 + n + 交点数”和格点数法。
    返回 (粗格点一致的比例, 粗格点多数的次数, 不一致的那些换细格点后一致的比例)。"""
    rng = np.random.default_rng(seed)
    same, over, bad = 0, 0, []
    for _ in range(trials):
        ch = chords_endpoints(n, rng)
        a, b = pieces_formula(ch), pieces_raster(ch, m)
        same += a == b
        over += b > a
        if a != b:
            bad.append(pieces_raster(ch, m_fine) == a)
    return same / trials, over, (float(np.mean(bad)) if bad else 1.0), len(bad)


def four_points_pairings():
    """圆周上 4 个点按角度排好记为 1、2、3、4，三种两两配对里只有 (1,3)(2,4) 交叉。"""
    return [((1, 2), (3, 4), False), ((1, 4), (2, 3), False), ((1, 3), (2, 4), True)]
