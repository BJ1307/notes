"""面包店做蛋糕（第 157 题）：要交 X 个合格蛋糕。每批烤几个自己定，每批固定 10 美元；
每个蛋糕独立以 1/2 成功；成功的必须留下，多出来的每个罚 30 美元。最小化期望总成本。
纸笔是主线：X = 1、2 解一个一元方程；X = 100、10⁶ 用“少烤一点、宁可短缺”的边际分析加正态近似。
这里的代码只用来核对。"""
from fractions import Fraction as F
from math import comb, erfc, sqrt, log

BATCH, PENALTY = 10, 30


def batch_cost(r, n, V, exact=True):
    """还差 r 个、这一批烤 n 个、之后按 V 做的期望成本。
    V(r) = 10 + P(0)V(r) + Σ_{k≥1} P(k)·[k<r: V(r−k)；k=r: 0；k>r: 30(k−r)]，解出 V(r)。"""
    half = F(1, 2) if exact else 0.5
    tot = 0
    for k in range(1, n + 1):
        pk = comb(n, k) * half ** n
        if k < r:
            tot += pk * V[r - k]
        elif k > r:
            tot += pk * PENALTY * (k - r)
    p0 = half ** n
    return (BATCH + tot) / (1 - p0)


def solve(X, exact=True, nmax=None):
    """动态规划：V[r] 和最优批量 best[r]（r = 0..X）。"""
    V = [F(0) if exact else 0.0]
    best = [0]
    for r in range(1, X + 1):
        hi = nmax or (2 * r + 6)
        lo = 1 if r < 40 else max(1, best[-1] - 6)
        cands = [(batch_cost(r, n, V, exact), n) for n in range(lo, min(hi, 2 * r + 6) + 1)]
        v, n = min(cands)
        V.append(v)
        best.append(n)
    return V, best


def x1_bake_two():
    """X = 1 每次烤两个：V = 10 + V/4 + (1/4)·30 → V = 70/3。"""
    return F(70, 3)


def x2_compare():
    """X = 2 时第一批烤 n 个（之后最优）的期望成本，n = 1..5。"""
    V, _ = solve(1)
    V = V + [None]
    out = {}
    for n in range(1, 6):
        # V2 出现在 k = 0 的项里，单独解
        tot = 0
        for k in range(1, n + 1):
            pk = F(comb(n, k), 2 ** n)
            if k == 1:
                tot += pk * V[1]
            elif k > 2:
                tot += pk * PENALTY * (k - 2)
        out[n] = (BATCH + tot) / (1 - F(1, 2 ** n))
    return out


def Q(z):
    """标准正态的右尾 P(Z > z)。"""
    return 0.5 * erfc(z / sqrt(2))


def z_for(vprime):
    """边际条件 30·P(Z > z) = V'：二分求 z。"""
    lo, hi = 0.0, 10.0
    for _ in range(80):
        m = (lo + hi) / 2
        if PENALTY * Q(m) > vprime:
            lo = m
        else:
            hi = m
    return lo


def first_batch_paper(X, vprime):
    """纸笔近似：成功数 S ≈ N(n/2, n/4)，σ ≈ √(X/2)；第一批少烤 2zσ 个，z 由 30·Q(z) = V' 决定。"""
    z = z_for(vprime)
    sigma = sqrt(X / 2)
    return z, sigma, 2 * X - 2 * z * sigma
