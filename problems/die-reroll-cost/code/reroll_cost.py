"""n 面骰子，收入是点数；第一次掷付 x，之后每重掷一次付 d。只用来核对页面里的手算。"""
from fractions import Fraction as F


def value_threshold(n, d, t):
    """点数 ≥ t 就收下：期望收入（扣掉重掷费，不含第一次的 x）。(n + t)/2 − d(t − 1)/(n − t + 1)。"""
    return F(n + t, 2) - F(d) * (t - 1) / (n - t + 1)


def best(n, d):
    vals = {t: value_threshold(n, d, t) for t in range(1, n + 1)}
    m = max(vals.values())
    return [t for t, v in vals.items() if v == m], m


def value_iteration(n, d, iters=100000):
    V = 0.0
    for _ in range(iters):
        V_new = sum(max(f, V - d) for f in range(1, n + 1)) / n
        if abs(V_new - V) < 1e-13:
            break
        V = V_new
    return V
