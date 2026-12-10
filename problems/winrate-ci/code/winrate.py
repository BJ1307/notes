"""第 56 题：胜率约 50%，想让胜率的置信区间是 ±2%，需要多少笔交易？

答案 n = z²·p(1−p)/E² = 1.96²·0.25/0.02² ≈ 2401（取 z = 2 就是 2500）。本文件：
  n_required        公式，各种误差范围和置信水平的表
  half_widths       n 笔交易时 Wald、Wilson、Clopper–Pearson（精确）区间的半宽
  n_exact           用 Clopper–Pearson 区间时需要的 n（二分查找 + 逐个试）
  coverage_iid      模拟：交易独立时，p̂ ± 2% 盖住真实胜率的比例
  coverage_markov   模拟：相邻交易的输赢正相关时（马尔可夫链），同样的 ±2% 只盖住多少
  n_power           想证明"胜率 > 50%"而不只是"区间宽 ±2%"时需要的 n
随机数用 splitmix64，和 C++ 逐位一致。
"""
from math import ceil, erf, exp, lgamma, log, sqrt

import numpy as np

Z = {0.90: 1.6448536269514722, 0.95: 1.959963984540054, 0.99: 2.5758293035489004}
Z80 = 0.8416212335729143            # 标准正态的 80% 分位数（检验力 80%）

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)


def phi(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


# ---------- 1. 公式 ----------

def n_required(E, p=0.5, conf=0.95, z=None):
    """胜率的 Wald 区间 p̂ ± z√(p(1−p)/n) 的半宽 ≤ E，解出 n ≥ z²p(1−p)/E²，向上取整。"""
    z = Z[conf] if z is None else z
    return ceil(z * z * p * (1 - p) / (E * E) - 1e-9)


def wald_half(n, p=0.5, z=Z[0.95]):
    return z * sqrt(p * (1 - p) / n)


def wilson_half(n, k, z=Z[0.95]):
    """Wilson 区间的半宽。"""
    p = k / n
    return z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)


# ---------- 2. Clopper–Pearson 精确区间 ----------

_LOGFACT = {}


def log_fact(n):
    """[log 0!, log 1!, ..., log n!]（同一个 n 只算一次）。"""
    if n not in _LOGFACT:
        _LOGFACT[n] = np.array([lgamma(i + 1) for i in range(n + 1)])
    return _LOGFACT[n]


def binom_cdf_le(k, n, p):
    """P(X ≤ k)，X ~ Binomial(n, p)：每一项在对数空间算好再取 exp、相加。"""
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    lf = log_fact(n)
    i = np.arange(k + 1)
    terms = np.exp(lf[n] - lf[i] - lf[n - i] + i * log(p) + (n - i) * log(1 - p))
    return min(float(terms.sum()), 1.0)


def clopper_pearson(k, n, alpha=0.05, iters=60):
    """精确区间：下界 L 满足 P(X ≥ k | L) = α/2，上界 U 满足 P(X ≤ k | U) = α/2。都用二分法解。"""
    lo, hi = 0.0, 1.0
    if k > 0:
        a, b = 0.0, k / n
        for _ in range(iters):                       # P(X ≥ k | p) 随 p 增大而增大
            m = (a + b) / 2
            if 1 - binom_cdf_le(k - 1, n, m) < alpha / 2:
                a = m
            else:
                b = m
        lo = (a + b) / 2
    if k < n:
        a, b = k / n, 1.0
        for _ in range(iters):                       # P(X ≤ k | p) 随 p 增大而减小
            m = (a + b) / 2
            if binom_cdf_le(k, n, m) > alpha / 2:
                a = m
            else:
                b = m
        hi = (a + b) / 2
    return lo, hi


def half_widths(n):
    """胜率正好一半（n 为奇数时取 k = (n−1)/2）时三种区间的半宽。"""
    k = n // 2
    lo, hi = clopper_pearson(k, n)
    return dict(n=n, k=k, wald=wald_half(n, k / n), wilson=wilson_half(n, k), cp=(hi - lo) / 2)


def n_exact(E=0.02, start=2400):
    """Clopper–Pearson 区间半宽 ≤ E 所需的最小 n（胜率一半）。"""
    n = start
    while half_widths(n)["cp"] > E:
        n += 1
    return n


# ---------- 3. 模拟 ----------

def uniforms_range(seed, start, count):
    """splitmix64 第 start+1 .. start+count 个输出变成 (0, 1] 上的均匀数（可以分段取，省内存）。"""
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(start + 1, start + count + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        z = z ^ (z >> np.uint64(31))
    return ((z >> np.uint64(11)).astype(np.float64) + 1.0) * 2.0 ** -53


def binom_cdf_table(n, p):
    """[P(X ≤ 0), ..., P(X ≤ n)]，逐项累加（和 C++ 同样的顺序）。"""
    out, s = [], 0.0
    lp, lq = log(p), log(1 - p)
    for k in range(n + 1):
        s += exp(lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1) + k * lp + (n - k) * lq)
        out.append(s)
    return np.array(out)


def coverage_iid(p, n, reps, seed, E=0.02):
    """独立交易：胜的笔数 ~ Binomial(n, p)，用逆累积分布抽样。返回 (±E 的覆盖率, Wald 95% 区间的覆盖率)。"""
    cdf = binom_cdf_table(n, p)
    u = uniforms_range(seed, 0, reps)
    k = np.minimum(np.searchsorted(cdf, u, side="left"), n)
    ph = k / n
    fixed = np.mean(np.abs(ph - p) <= E)
    wald = np.mean(np.abs(ph - p) <= Z[0.95] * np.sqrt(ph * (1 - ph) / n))
    return float(fixed), float(wald)


def coverage_markov(rho, n, reps, seed, E=0.02):
    """输赢是一条对称的两状态马尔可夫链：下一笔和这一笔结果相同的概率 (1 + ρ)/2，相邻两笔的相关系数是 ρ。

    第一笔 50% 赢；之后每一步用一个均匀数决定"保持"还是"翻转"。随机数顺序：第 t 步、第 r 次模拟 → 下标 t·reps + r。
    返回 (p̂ 落在 0.5 ± E 内的比例, 胜率估计的标准差)。
    """
    stay = (1 + rho) / 2
    state = uniforms_range(seed, 0, reps) <= 0.5            # True = 赢
    wins = state.astype(np.int64)
    for t in range(1, n):
        u = uniforms_range(seed, t * reps, reps)
        state = np.where(u <= stay, state, ~state)
        wins += state
    ph = wins / n
    return float(np.mean(np.abs(ph - 0.5) <= E)), float(ph.std(ddof=1))


def markov_theory(rho, n, E=0.02):
    """近似：Var(p̂) ≈ p(1−p)/n · (1+ρ)/(1−ρ)，覆盖率 ≈ 2Φ(E/sd) − 1；保持 ±E 需要的 n 乘以 (1+ρ)/(1−ρ)。"""
    sd = sqrt(0.25 / n * (1 + rho) / (1 - rho))
    return 2 * phi(E / sd) - 1, sd, ceil(n_required(E) * (1 + rho) / (1 - rho) - 1e-9)


# ---------- 4. 区间宽度 vs 证明有优势 ----------

def n_power(p1=0.52, p0=0.5, alpha=0.05, one_sided=True):
    """想在真实胜率 p1 时以 80% 的把握拒绝"胜率 = p0"：n = ((z_α√(p0(1−p0)) + z_β√(p1(1−p1))) / (p1 − p0))²。"""
    za = Z[0.90] if one_sided else Z[0.95]
    return ceil(((za * sqrt(p0 * (1 - p0)) + Z80 * sqrt(p1 * (1 - p1))) / (p1 - p0)) ** 2)


def breakeven(payoff_ratio):
    """平均赢 W、平均亏 L，R = W/L。每笔期望 = pW − (1−p)L > 0 ⇔ p > 1/(1 + R)。"""
    return 1 / (1 + payoff_ratio)


if __name__ == "__main__":
    print(n_required(0.02), n_required(0.02, z=2), n_required(0.01))
    print(half_widths(2401), n_exact())
    print(coverage_iid(0.5, 2401, 20000, 21), coverage_iid(0.6, 2401, 20000, 22))
    print(coverage_markov(0.2, 2401, 2000, 23), markov_theory(0.2, 2401))
    print(coverage_markov(0.2, 3602, 2000, 24))
    print(n_power(), breakeven(1.0), breakeven(1.5))
