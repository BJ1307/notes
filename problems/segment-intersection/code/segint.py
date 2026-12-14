"""两条线段是否相交：独立的参考实现（解参数方程，用分数精确计算）、交点或重叠部分、各种情形的例子、浮点误差的例子。只用来核对页面。"""
from fractions import Fraction as Fr
from itertools import product
import random

import segint_exam as E

CASES = [
    ("一般相交", (0, 0), (4, 4), (0, 4), (4, 0), True),
    ("端点在另一条线段中间（T 形）", (0, 0), (4, 0), (2, 0), (2, 3), True),
    ("两个端点重合", (0, 0), (2, 2), (2, 2), (4, 0), True),
    ("共线且重叠", (0, 0), (3, 0), (2, 0), (5, 0), True),
    ("共线但不重叠", (0, 0), (2, 0), (3, 0), (5, 0), False),
    ("平行不共线", (0, 0), (4, 0), (0, 2), (4, 2), False),
    ("直线相交、线段不相交", (0, 0), (2, 2), (4, 0), (4, 6), False),
    ("退化成一个点、落在线段上", (2, 1), (2, 1), (0, 0), (4, 2), True),
]


def reference(a, b, c, d):
    """解 a + s(b − a) = c + t(d − c)，s、t ∈ [0, 1]；平行时分共线和不共线；退化成点的单独处理。全用分数。"""
    a, b, c, d = [tuple(Fr(v) for v in p) for p in (a, b, c, d)]
    r = (b[0] - a[0], b[1] - a[1])
    q = (d[0] - c[0], d[1] - c[1])
    if r == (0, 0) and q == (0, 0):
        return a == c
    if r == (0, 0):
        return _point_on(a, c, d)
    if q == (0, 0):
        return _point_on(c, a, b)
    den = r[0] * q[1] - r[1] * q[0]
    w = (c[0] - a[0], c[1] - a[1])
    if den != 0:
        s = (w[0] * q[1] - w[1] * q[0]) / den
        t = (w[0] * r[1] - w[1] * r[0]) / den
        return 0 <= s <= 1 and 0 <= t <= 1
    if w[0] * r[1] - w[1] * r[0] != 0:
        return False  # 平行但不共线
    # 共线：投影到方向 r 上比较区间
    rr = r[0] * r[0] + r[1] * r[1]
    t0 = (w[0] * r[0] + w[1] * r[1]) / rr
    t1 = t0 + (q[0] * r[0] + q[1] * r[1]) / rr
    lo, hi = min(t0, t1), max(t0, t1)
    return hi >= 0 and lo <= 1


def _point_on(p, a, b):
    """点 p 在线段 ab 上（ab 不退化）。"""
    r = (b[0] - a[0], b[1] - a[1])
    w = (p[0] - a[0], p[1] - a[1])
    if r[0] * w[1] - r[1] * w[0] != 0:
        return False
    t = (w[0] * r[0] + w[1] * r[1]) / (r[0] * r[0] + r[1] * r[1])
    return 0 <= t <= 1


def intersection(a, b, c, d):
    """交点：不相交返回 None；交于一点返回该点；共线重叠返回重叠部分的两个端点。用分数。"""
    if not E.intersect(a, b, c, d):
        return None
    a, b, c, d = [tuple(Fr(v) for v in p) for p in (a, b, c, d)]
    r = (b[0] - a[0], b[1] - a[1])
    q = (d[0] - c[0], d[1] - c[1])
    den = r[0] * q[1] - r[1] * q[0]
    if den != 0:
        w = (c[0] - a[0], c[1] - a[1])
        t = (w[0] * q[1] - w[1] * q[0]) / den
        return (a[0] + t * r[0], a[1] + t * r[1])
    # 共线（或退化）：同一条直线上的点按 (x, y) 的字典序排列，就是沿直线的顺序
    segs = [sorted([a, b]), sorted([c, d])]
    lo = max(segs[0][0], segs[1][0])
    hi = min(segs[0][1], segs[1][1])
    return lo if lo == hi else (lo, hi)


def exhaustive(n=3):
    """n×n 整数网格上所有 4 个点的组合：考场代码和参考实现逐一比较。返回 (总数, 不一致数, 相交数, 各类边界情形数)。"""
    grid = list(product(range(n), repeat=2))
    bad = hit = col = touch = 0
    total = 0
    for a, b, c, d in product(grid, repeat=4):
        total += 1
        e = E.intersect(a, b, c, d)
        r = reference(a, b, c, d)
        bad += e != r
        hit += r
        if E.cross(a, b, c) == 0 and E.cross(a, b, d) == 0:
            col += 1
        elif r and 0 in (E.cross(a, b, c), E.cross(a, b, d), E.cross(c, d, a), E.cross(c, d, b)):
            touch += 1
    return total, bad, hit, col, touch


def random_check(trials=20000, span=10, seed=0):
    rng = random.Random(seed)
    bad = 0
    for _ in range(trials):
        pts = [(rng.randint(-span, span), rng.randint(-span, span)) for _ in range(4)]
        bad += E.intersect(*pts) != reference(*pts)
    return bad


def float_trouble():
    """浮点例子：ab 沿 y = x，cd 从 b 出发往外走，数学上两条线段在 b 点相接。
    但 c 写成 (0.1 + 0.2, 0.3)，浮点里 0.1 + 0.2 = 0.30000000000000004，c 稍微偏到了直线外面、线段外面。"""
    a, b = (0.0, 0.0), (0.3, 0.3)
    c, d = (0.1 + 0.2, 0.3), (0.5, 0.6)
    fa, fb = (Fr(0), Fr(0)), (Fr("0.3"), Fr("0.3"))
    fc, fd = (Fr("0.1") + Fr("0.2"), Fr("0.3")), (Fr("0.5"), Fr("0.6"))
    return E.cross(a, b, c), E.intersect(a, b, c, d), E.cross(fa, fb, fc), E.intersect(fa, fb, fc, fd)
