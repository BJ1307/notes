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


# ---------- 拓展 1：可以重掷两次（连续版本） ----------

def cdf2(a, b, x):
    """第一次阈值 a、第二次阈值 b（a ≥ b）时最后结果的分布函数：
    第一次就在 [a, x] 留下；第一次小于 a、第二次在 [b, x] 留下；前两次都小、第三次 ≤ x。"""
    if x < b:
        return a * b * x
    if x < a:
        return a * (x - b) + a * b * x
    return (x - a) + a * (x - b) + a * b * x


def two_reroll_conditions(a, b):
    """对称均衡的两个条件（对手也用 (a, b)）：
    最后一次重掷前手里正好是 b：留下 G(b) 等于重掷的平均 A = ∫G；
    第一次手里正好是 a：留下 G(a) 等于“重掷、还剩一次机会”的值 V1 = A·b + ∫_b^1 G。"""
    pts = [0.0, b, a, 1.0]
    def integral(lo, hi):                       # G 分段线性，每段用梯形精确积分
        tot = 0.0
        for p, q in zip(pts, pts[1:]):
            l, h = max(p, lo), min(q, hi)
            if h > l:
                tot += (cdf2(a, b, l) + cdf2(a, b, h)) / 2 * (h - l)
        return tot
    A = integral(0.0, 1.0)
    V1 = A * b + integral(b, 1.0)
    return cdf2(a, b, b) - A, cdf2(a, b, a) - V1


def two_reroll_eq():
    """解两个条件（二维牛顿法，数值导数）。返回 (a, b)。"""
    a, b = 0.75, 0.6
    for _ in range(60):
        f1, f2 = two_reroll_conditions(a, b)
        h = 1e-7
        g11 = (two_reroll_conditions(a + h, b)[0] - f1) / h
        g12 = (two_reroll_conditions(a, b + h)[0] - f1) / h
        g21 = (two_reroll_conditions(a + h, b)[1] - f2) / h
        g22 = (two_reroll_conditions(a, b + h)[1] - f2) / h
        det = g11 * g22 - g12 * g21
        a -= (f1 * g22 - f2 * g12) / det
        b -= (g11 * f2 - g21 * f1) / det
    return a, b


def final_dist2(k1, k2, n):
    """离散 n 面骰、重掷两次：第一次 ≥ k1 留，第二次 ≥ k2 留，第三次必须留。"""
    d = [F(0)] * (n + 1)
    for v in range(1, n + 1):
        d[v] += F(1, n) if v >= k1 else 0
        d[v] += F(k1 - 1, n) * (F(1, n) if v >= k2 else 0)
        d[v] += F(k1 - 1, n) * F(k2 - 1, n) * F(1, n)
    return d


def best_response2(opp, n):
    """对手最后分布 opp 时，离散版两次重掷的最优阈值（倒推）：最后一次比平均，第一次比“还能重掷一次”的值。"""
    below, w = F(0), [F(0)] * (n + 1)
    for v in range(1, n + 1):
        w[v] = below + opp[v] / 2
        below += opp[v]
    A = sum(w[1:]) / n
    V1 = sum(max(x, A) for x in w[1:]) / n
    k2 = min(v for v in range(1, n + 2) if v == n + 1 or w[v] >= A)
    k1 = min(v for v in range(1, n + 2) if v == n + 1 or w[v] >= V1)
    return k1, k2


# ---------- 拓展 2：平局算两人都输 ----------

def win_only(k1, k2, n=6):
    """只算赢的概率（平局两人都算输）。"""
    return outcome(k1, k2, n)[0]


def best_responses_win_only(opp_k, n=6):
    vals = {k: win_only(k, opp_k, n) for k in range(1, n + 2)}
    m = max(vals.values())
    return [k for k in vals if vals[k] == m], m
