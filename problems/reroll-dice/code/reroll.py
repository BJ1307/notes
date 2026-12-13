"""两人各掷一颗骰子、最多重掷一次，最后的点数大的人赢（第 145 题）。看不到对方在做什么。
策略 = 阈值 k：第一次掷出 ≥ k 就留，否则重掷（重掷的结果必须留）。k = 1 是从不重掷，k = n + 1 是总重掷。
赢的概率按“赢 + 平局的一半”算；连续版本把骰子换成 U[0, 1]，阈值 t。"""
from fractions import Fraction as F
from functools import lru_cache
from math import sqrt


@lru_cache(maxsize=None)
def final_dist(k, n=6):
    """阈值 k 时最后点数的分布 {点数: 概率}。"""
    d = {v: F(0) for v in range(1, n + 1)}
    for r in range(1, n + 1):
        if r >= k:
            d[r] += F(1, n)
        else:
            for s in range(1, n + 1):
                d[s] += F(1, n * n)
    return d


def ev(k, n=6):
    return sum(v * p for v, p in final_dist(k, n).items())


def outcome(k1, k2, n=6):
    """(我赢的概率, 平局的概率)。"""
    d1, d2 = final_dist(k1, n), final_dist(k2, n)
    win = sum(d1[a] * d2[b] for a in d1 for b in d2 if a > b)
    tie = sum(d1[a] * d2[a] for a in d1)
    return win, tie


@lru_cache(maxsize=None)
def score(k1, k2, n=6):
    """赢的概率 + 平局的一半（对称零和，平局各算一半）。用前缀和：Σ_x P₁(x)·[P₂(< x) + P₂(x)/2]。"""
    d1, d2 = final_dist(k1, n), final_dist(k2, n)
    below, tot = F(0), F(0)
    for x in range(1, n + 1):
        tot += d1[x] * (below + d2[x] / 2)
        below += d2[x]
    return tot


def value_keep(v, opp_k, n=6):
    """对手用阈值 opp_k，我手里是 v 并且留下：赢 + 平局一半。"""
    d = final_dist(opp_k, n)
    return sum(p for b, p in d.items() if b < v) + d[v] / 2


def value_reroll(opp_k, n=6):
    """我重掷：新点数 1 到 n 等可能，必须留。"""
    return sum(value_keep(v, opp_k, n) for v in range(1, n + 1)) / n


def best_responses(opp_k, n=6):
    vals = {k: score(k, opp_k, n) for k in range(1, n + 2)}
    m = max(vals.values())
    return [k for k in vals if vals[k] == m], m


def symmetric_equilibria(n=6):
    """对称的纯策略均衡：阈值 k 是对它自己的最优反应。"""
    return [k for k in range(1, n + 2) if k in best_responses(k, n)[0]]


# ---------- 连续版本 U[0, 1] ----------

def cdf(t, x):
    """阈值 t 时最后结果的分布函数：x < t 时 t·x；x ≥ t 时 t·x + (x − t)。"""
    return t * x if x < t else t * x + (x - t)


def win_cont(a, b):
    """连续版本：阈值 a 的人赢阈值 b 的人的概率 ∫ F_b(x) dF_a(x)。
    F_a 的密度：x < a 时是 a，x ≥ a 时是 1 + a。F_b 是分段线性，按分段点精确积分（每段上被积函数是一次函数，用梯形就是精确的）。"""
    pts = sorted({0.0, a, b, 1.0})
    tot = 0.0
    for lo, hi in zip(pts, pts[1:]):
        if hi <= lo:
            continue
        mid = (lo + hi) / 2
        dens = a if mid < a else 1 + a
        tot += dens * (cdf(b, lo) + cdf(b, hi)) / 2 * (hi - lo)
    return tot


def best_threshold_cont(b):
    """对手阈值 b 时我的最优阈值：留下 x 的赢面 F_b(x) 等于重掷的赢面 ∫F_b，解出 x。"""
    avg = b ** 3 / 2 + ((1 + b) * (1 - b * b) / 2 - b * (1 - b))      # ∫₀¹ F_b = (1 − b + b²)/2
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if cdf(b, mid) < avg:
            lo = mid
        else:
            hi = mid
    return hi


GOLDEN = (sqrt(5) - 1) / 2
