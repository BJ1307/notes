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


# ---------- 大订单：用 numpy 做浮点动态规划（第 3、4 问的核对） ----------

def _pmf_window(n, width=10):
    """Binomial(n, 1/2) 在均值 ±width 个标准差内的 k 和概率（窗口外的概率小于 1e-20，忽略）。"""
    import numpy as np
    from scipy.special import gammaln
    mu, sd = n / 2, n ** 0.5 / 2
    lo, hi = max(1, int(mu - width * sd) - 1), min(n, int(mu + width * sd) + 1)
    k = np.arange(lo, hi + 1)
    logp = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) - n * np.log(2)
    return k, np.exp(logp)


def _cost_np(r, n, Varr, slope, penalty=PENALTY):
    """还差 r、这批烤 n 个、之后最优的期望成本（浮点）。r − k 超出表格时用 V(R) + slope·ln(·/R) 外推。"""
    import numpy as np
    k, p = _pmf_window(n)
    R = len(Varr) - 1
    short = r - k
    vals = np.where(short > 0, 0.0, penalty * (k - r).astype(float))
    m = short > 0
    s = short[m]
    inside = s <= R
    v = np.empty(s.shape)
    v[inside] = Varr[s[inside]]
    v[~inside] = Varr[R] + slope * np.log(s[~inside] / R)
    vals[m] = v
    return (BATCH + float(p @ vals)) / (1 - 0.5 ** n)


def solve_np(R=12000, penalty=PENALTY):
    """V(r)、最优批量（r = 0..R）。小的 r 全搜，大的 r 在“上一个最优值 + 2”附近 ±8 搜。"""
    import numpy as np
    V = np.zeros(R + 1)
    best = np.zeros(R + 1, dtype=int)
    prev = 1
    for r in range(1, R + 1):
        rng = range(1, 2 * r + 7) if r < 60 else range(prev + 2 - 8, prev + 2 + 9)
        bv, bn = min((_cost_np(r, n, V[:r], 0.0, penalty), n) for n in rng)
        V[r], best[r], prev = bv, bn, bn
    return V, best


def big_first_batch(X, V, penalty=PENALTY):
    """大订单 X 的第一批：在 2X 往下 12 个 √(2X) 的范围里先粗搜（步长 10），再在最优点附近细搜。
    返回 (n, 2X − n, 期望成本)。"""
    import numpy as np
    R = len(V) - 1
    slope = (V[R] - V[R // 2]) / np.log(2.0)
    s = int((2 * X) ** 0.5)
    bv, bn = min((_cost_np(X, n, V, slope, penalty), n) for n in range(2 * X - 12 * s, 2 * X + 1, 10))
    bv, bn = min((_cost_np(X, n, V, slope, penalty), n) for n in range(bn - 10, bn + 11))
    return bn, 2 * X - bn, bv


def big_curve(X, V, ds, penalty=PENALTY):
    """第一批比 2X 少烤 d 个时的期望总成本。"""
    import numpy as np
    R = len(V) - 1
    slope = (V[R] - V[R // 2]) / np.log(2.0)
    return [_cost_np(X, 2 * X - d, V, slope, penalty) for d in ds]


# ---------- 拓展：罚款 c、成功概率 p 一般时 ----------

def solve_pc(X, p=F(1, 2), c=PENALTY, nmax=12):
    """精确动态规划（分数）：每个蛋糕成功概率 p，多一个罚 c，每批 10。返回 V[0..X] 和最优批量。"""
    p, c = F(p), F(c)
    V, best = [F(0)], [0]
    for r in range(1, X + 1):
        cands = []
        for n in range(1, nmax + 1):
            tot = F(0)
            for k in range(1, n + 1):
                pk = comb(n, k) * p ** k * (1 - p) ** (n - k)
                tot += pk * (V[r - k] if k < r else (0 if k == r else c * (k - r)))
            cands.append(((BATCH + tot) / (1 - (1 - p) ** n), n))
        v, n = min(cands)
        V.append(v); best.append(n)
    return V, best


def x1_formula(n, c=PENALTY):
    """X = 1、每次烤 n 个（p = 1/2）：V = (10 + c·(n/2 − 1 + 2^{-n})) / (1 − 2^{-n})。"""
    q = F(1, 2 ** n)
    return (BATCH + F(c) * (F(n, 2) - 1 + q)) / (1 - q)


def x1_two_vs_one(p, c=PENALTY):
    """X = 1、成功概率 p：每次 2 个减去每次 1 个的期望成本。负数说明 2 个更好。"""
    p = F(p)
    return (BATCH + F(c) * p * p) / (1 - (1 - p) ** 2) - BATCH / p
