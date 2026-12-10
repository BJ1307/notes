"""第 44 题：夏普相同、收益相同的两个策略，HFT 每天 2000 笔，MFT 每天 200 笔，PM 怎么分配资源、只能选一个选哪个。

模型：每笔交易的盈亏独立，均值 μ、标准差 s；每天 N 笔。
  日均盈亏 = N·μ，日标准差 = √N·s，日夏普 = √N·μ/s。
"夏普相同、收益相同" = 日均盈亏 R 相同、日标准差 D 相同，于是
  μ = R/N，s = D/√N，单笔的"夏普" μ/s = 日夏普/√N。
"""
from math import erf, sqrt

import numpy as np
from scipy.signal import lfilter

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)
TWO53 = 2.0 ** -53
N_HFT, N_MFT = 2000, 200


def splitmix64(seed, n):
    """splitmix64 的前 n 个输出（和 C++ 版本逐位相同）。"""
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        return z ^ (z >> np.uint64(31))


def normals(seed, n):
    """Box–Muller，每两个均匀数一个标准正态。"""
    o = splitmix64(seed, 2 * n)
    u1 = ((o[0::2] >> np.uint64(11)).astype(np.float64) + 1.0) * TWO53
    u2 = (o[1::2] >> np.uint64(11)).astype(np.float64) * TWO53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def uniforms(seed, n):
    return (splitmix64(seed, n) >> np.uint64(11)).astype(np.float64) * TWO53


# ---------- 1. 单笔交易的账 ----------

def per_trade(R, D, N):
    """返回 (单笔均值 μ, 单笔标准差 s, 单笔夏普 μ/s)。"""
    mu, s = R / N, D / sqrt(N)
    return mu, s, mu / s


def sharpe_after_extra_cost(sr, N, delta, R):
    """每笔多付 delta 的成本以后的年化夏普：日均值变成 R − N·delta，波动不变。"""
    return sr * (1 - N * delta / R)


# ---------- 2. t 统计量只和天数有关，和笔数无关 ----------

def t_stat(sr_annual, years):
    """日收益独立时，检验"均值 > 0"的 t 统计量 = 日夏普 × √天数 = 年化夏普 × √年数。"""
    return sr_annual * sqrt(years)


# ---------- 3. 容量：平方根律下，规模放大 k 倍 ----------

def capacity_curve(N, R, c, ks):
    """每笔的规模放大 k 倍：毛收益 ∝ k，冲击成本 ∝ k^1.5。

    现在（k = 1）每笔净赚 R/N，其中已经付了冲击 c，所以毛边际 e = R/N + c。
    每天净收益 net(k) = N·(e·k − c·k^1.5)。返回 [(k, net(k)/R)]：以现在的日收益为 1。
    """
    e = R / N + c
    return [(k, N * (e * k - c * k ** 1.5) / R) for k in ks]


def capacity_peak(N, R, c):
    """net(k) 的最大值点：e = 1.5·c·√k  =>  k* = (2e/(3c))²；返回 (k*, net(k*)/R, 收益率降到 0 的 k0 = (e/c)²)。"""
    e = R / N + c
    k_star = (2 * e / (3 * c)) ** 2
    return k_star, N * (e * k_star - c * k_star ** 1.5) / R, (e / c) ** 2


# ---------- 4. 两个都要：组合夏普 ----------

def combined_sharpe(s1, s2, rho):
    """两个策略按最优比例组合（均值方差最优）的夏普：√((S1² + S2² − 2ρS1S2)/(1 − ρ²))。ρ = 1 时退化为较大者。"""
    if rho >= 1:
        return max(s1, s2)
    return sqrt((s1 * s1 + s2 * s2 - 2 * rho * s1 * s2) / (1 - rho * rho))


# ---------- 5. 夏普的"可信度"：日收益有自相关时 √252 年化会高估 ----------

def lo_factor(phi, q=252):
    """Lo (2002)：日收益是 AR(1)、自相关 φ 时，正确的年化夏普 = 日夏普 × q / √(q + 2Σ_{k=1}^{q−1}(q−k)φ^k)。

    返回 正确年化 / (日夏普 × √q) 的比值；φ > 0 时小于 1。
    """
    s = sum((q - k) * phi ** k for k in range(1, q))
    return q / sqrt(q + 2 * s) / sqrt(q)


def autocorr_sim(phi, years=100, trials=100, seed=11):
    """模拟 AR(1) 日收益（日夏普固定），比较"日夏普 × √252"和"用年收益直接算的年化夏普"。

    年数取得很长（100 年），是为了让"用年收益算"的那个估计足够准。
    返回 (日夏普 × √252 的平均, 年收益算出的夏普的平均, Lo 的理论值)。
    """
    days = 252 * years
    sr_daily = 2.0 / sqrt(252)                     # 名义上的年化夏普 2
    a = sqrt(1 - phi * phi)                        # 让 y 的方差恒为 1
    naive, true = 0.0, 0.0
    for k in range(trials):
        z = normals(seed * 100_003 + k, days)
        # y[0] = z[0]；y[t] = φ·y[t−1] + a·z[t]。scipy 的 lfilter 做同样的递推，比 Python 循环快
        y = lfilter([a], [1.0, -phi], z)
        y += (1 - a) * z[0] * phi ** np.arange(days)   # lfilter 给的 y[0] 是 a·z[0]，补成 z[0]
        x = sr_daily + y                           # 日收益：均值 sr_daily，标准差 1
        naive += x.mean() / x.std(ddof=1) * sqrt(252)
        ann = x.reshape(years, 252).sum(axis=1)
        true += ann.mean() / ann.std(ddof=1)
    return naive / trials, true / trials, 2.0 * lo_factor(phi)


# ---------- 6. 夏普一样，尾部可以完全不一样 ----------

def tail_sim(pi=0.01, jump=6.0, years=10, trials=200, seed=5):
    """A：日收益正态。B：大部分时候正态，概率 pi 遇到一次 −jump 个标准差的冲击，整体均值和标准差调成和 A 一样。

    返回 {'A': (偏度, 最差一天, 1% 分位, 最大回撤), 'B': ...}，都以日标准差为单位，trials 次平均。
    """
    days = 252 * years
    m = 2.0 / sqrt(252)                            # 年化夏普 2
    # B 的构造：x = a·z + J·(I − pi)，I ~ Bernoulli(pi)。方差 a² + J²·pi(1−pi) = 1
    a = sqrt(1 - jump * jump * pi * (1 - pi))
    out = {"A": np.zeros(4), "B": np.zeros(4)}
    for k in range(trials):
        z = normals(seed * 100_003 + k, days)
        u = uniforms(seed * 100_003 + k + 50_000_000, days)
        xa = m + z
        xb = m + a * z - jump * ((u < pi).astype(float) - pi)
        for name, x in (("A", xa), ("B", xb)):
            c = x - x.mean()
            skew = (c ** 3).mean() / (c ** 2).mean() ** 1.5
            cum = np.cumsum(x)
            mdd = float((np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:] - cum).max())
            out[name] += np.array([skew, x.min(), np.quantile(x, 0.01), mdd])
    return {k: tuple(v / trials) for k, v in out.items()}


def phi_cdf(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


if __name__ == "__main__":
    R, D = 1.0, 1.0 * sqrt(252) / 2.0              # 年化夏普 2：R·252 / (D·√252) = 2
    for N in (N_HFT, N_MFT):
        print(N, per_trade(R, D, N))
    print(capacity_peak(N_HFT, R, 1e-4), capacity_peak(N_MFT, R, 1e-4))
    print(autocorr_sim(0.2, trials=20))
    print(tail_sim(trials=50))
