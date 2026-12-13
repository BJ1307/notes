"""从均匀随机数生成标准正态：逆变换、12 个均匀数相加、Box–Muller、Marsaglia 极坐标法。只用来核对页面里的手算。"""
import math
import random
from statistics import NormalDist

PHI = NormalDist()


def inverse_transform(rng):
    u = rng.random()
    while u == 0.0:
        u = rng.random()
    return PHI.inv_cdf(u)


def clt12(rng):
    return sum(rng.random() for _ in range(12)) - 6


def box_muller(rng):
    u1 = rng.random() or 1e-300
    u2 = rng.random()
    r = math.sqrt(-2 * math.log(u1))
    return r * math.cos(2 * math.pi * u2), r * math.sin(2 * math.pi * u2)


def polar(rng):
    """返回两个正态数，以及这次用了几对均匀数（被拒绝的也算）。"""
    tries = 0
    while True:
        tries += 1
        v1, v2 = 2 * rng.random() - 1, 2 * rng.random() - 1
        s = v1 * v1 + v2 * v2
        if 0 < s < 1:
            f = math.sqrt(-2 * math.log(s) / s)
            return v1 * f, v2 * f, tries


def sample(method, n=200000, seed=0):
    rng = random.Random(seed)
    out, uniforms = [], 0
    while len(out) < n:
        if method == "inverse":
            out.append(inverse_transform(rng)); uniforms += 1
        elif method == "clt12":
            out.append(clt12(rng)); uniforms += 12
        elif method == "box_muller":
            out.extend(box_muller(rng)); uniforms += 2
        elif method == "polar":
            a, b, t = polar(rng); out.extend((a, b)); uniforms += 2 * t
    return out[:n], uniforms / n


def summary(xs):
    n = len(xs)
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / n
    k = sum((x - m) ** 4 for x in xs) / n / v ** 2
    tail3 = sum(abs(x) > 3 for x in xs) / n
    xs_sorted = sorted(xs)
    ks = max(max(abs((i + 1) / n - PHI.cdf(x)), abs(i / n - PHI.cdf(x))) for i, x in enumerate(xs_sorted))
    return {"均值": m, "方差": v, "峰度": k, "P(|Z|>3)": tail3, "KS 距离": ks}


def clt12_tail(z=4.0):
    """12 个均匀数之和减 6 超过 z 的概率（Irwin–Hall 精确值），对比正态。"""
    s = z + 6
    from math import comb, factorial
    cdf = sum((-1) ** k * comb(12, k) * (s - k) ** 12 for k in range(int(s) + 1)) / factorial(12)
    return 1 - cdf, 1 - PHI.cdf(z)
