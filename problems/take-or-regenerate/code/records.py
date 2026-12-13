"""Five Rings 的版本：从 U(0,1) 一个一个抽，只要新数比之前的都大就继续；第一个“没创新高”的数结束游戏（也算一轮）。

N = 一共几轮，M = 抽到的最大数（= 递增段的最后一个），L = 最后那个没创新高的数，S = 所有数的和。
"""
from math import e, factorial, sqrt
import random


def p_more_than(n):
    """P(N > n) = 前 n 个数递增的概率 = 1/n!。"""
    return 1 / factorial(n)


def p_equal(n):
    """P(N = n) = 1/(n−1)! − 1/n! = (n − 1)/n!（n ≥ 2）。"""
    return (n - 1) / factorial(n) if n >= 2 else 0.0


def closed_forms():
    return {
        "E[N]": e,                       # Σ_{n≥0} 1/n!
        "E[N^2]": 3 * e,                 # Σ (2n+1)/n!
        "Var[N]": 3 * e - e * e,
        "E[M]": e - 2,                   # ∫ t · t e^t dt
        "P(M<=1/2)": 1 - sqrt(e) / 2,    # F(t) = e^t (t − 1) + 1
        "E[L]": (e - 2) / 2,             # 给定 M = t，L 在 (0, t) 上均匀
        "E[S]": e / 2,                   # Wald：E[N] × 1/2
    }


def cdf_max(t):
    """P(M ≤ t) = ∫₀ᵗ s eˢ ds = eᵗ (t − 1) + 1。"""
    from math import exp
    return exp(t) * (t - 1) + 1


def median_max(tol=1e-12):
    lo, hi = 0.0, 1.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf_max(mid) < 0.5 else (lo, mid)
    return (lo + hi) / 2


def play(rng):
    """玩一局，返回 (N, M, L, S)。"""
    best = rng.random()
    n, s = 1, best
    while True:
        x = rng.random()
        n += 1
        s += x
        if x <= best:
            return n, best, x, s
        best = x


def simulate(games=200_000, seed=0):
    rng = random.Random(seed)
    res = [play(rng) for _ in range(games)]
    N = [r[0] for r in res]
    mean = lambda v: sum(v) / len(v)
    m2 = mean([x * x for x in N])
    return {
        "E[N]": mean(N), "E[N^2]": m2, "Var[N]": m2 - mean(N) ** 2,
        "E[M]": mean([r[1] for r in res]), "P(M<=1/2)": mean([r[1] <= 0.5 for r in res]),
        "E[L]": mean([r[2] for r in res]), "E[S]": mean([r[3] for r in res]),
        "N": N, "M": [r[1] for r in res],
    }
