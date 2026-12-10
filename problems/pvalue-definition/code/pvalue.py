"""第 57 题：什么是 p 值。

  binom_pvalue     抛硬币的精确 p 值（双侧：所有"和观测一样不可能或更不可能"的结果的概率之和）
  z_pvalue         正态近似下的双侧 p 值 2(1 − Φ(|z|))
  simulate         模拟很多次 z 检验，看 p 值的分布：原假设成立时是均匀分布，有效应时挤向 0
  hacking          试 m 个毫无用处的信号，至少一个 p < 0.05 的概率
  false_discovery  "p < 0.05 的结果里有多少是假的"：取决于先验和检验力
随机数用 splitmix64 + Box–Muller，和 C++ 逐位一致。
"""
from math import comb, erf, erfc, sqrt

import numpy as np

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)


def splitmix64(seed, n):
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        return z ^ (z >> np.uint64(31))


def normals(seed, n):
    """n 个标准正态数（每个用两个 64 位随机数）。"""
    o = splitmix64(seed, 2 * n)
    u1 = ((o[0::2] >> np.uint64(11)).astype(np.float64) + 1.0) * 2.0 ** -53
    u2 = (o[1::2] >> np.uint64(11)).astype(np.float64) * 2.0 ** -53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


# ---------- 1. 抛硬币的精确 p 值 ----------

def binom_pmf(n, p=0.5):
    """[P(X = 0), ..., P(X = n)]，X ~ Binomial(n, p)。"""
    return [comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]


def binom_pvalue(k, n, p=0.5, side="two"):
    """原假设"正面概率是 p"下，看到 k 次正面的 p 值。

    two：所有概率 ≤ P(X = k) 的结果加起来（和观测一样不可能或更不可能）
    greater：P(X ≥ k)；less：P(X ≤ k)
    """
    pm = binom_pmf(n, p)
    if side == "greater":
        return sum(pm[k:])
    if side == "less":
        return sum(pm[:k + 1])
    return sum(q for q in pm if q <= pm[k] * (1 + 1e-12))


# ---------- 2. 正态近似 ----------

def phi(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


def z_pvalue(z):
    """双侧 p 值 = 2(1 − Φ(|z|)) = erfc(|z|/√2)。"""
    return erfc(abs(z) / sqrt(2))


# ---------- 3. 模拟：p 值的分布 ----------

def simulate(effect, n, reps, seed):
    """每次实验：n 个观测 ~ N(effect, 1)，检验"均值 = 0"，z = 样本均值 × √n（方差已知为 1）。返回 reps 个 p 值。

    随机数顺序：第 r 次实验的第 i 个观测是第 r·n + i 个正态数。
    """
    x = normals(seed, reps * n).reshape(reps, n) + effect
    z = x.mean(axis=1) * sqrt(n)
    return np.array([z_pvalue(v) for v in z])


def histogram(p, bins=10):
    """p 值落在 [0, 0.1)、[0.1, 0.2)、…… 各个区间的个数。"""
    idx = np.minimum((p * bins).astype(int), bins - 1)    # 第几个区间（p = 1 归到最后一个）
    return [int(c) for c in np.bincount(idx, minlength=bins)]


def power(effect, n, alpha_z=1.959963984540054):
    """真实均值为 effect 时，双侧 5% 检验拒绝的概率（两侧都算）。"""
    m = effect * sqrt(n)
    return (1 - phi(alpha_z - m)) + phi(-alpha_z - m)


# ---------- 4. 试很多次 ----------

def hacking(m, n, reps, seed, alpha=0.05):
    """每次"研究"试 m 个毫无用处的信号，各做一次 z 检验，只要有一个 p < alpha 就宣布发现。返回宣布发现的比例。"""
    x = normals(seed, reps * m * n).reshape(reps, m, n)
    z = x.mean(axis=2) * sqrt(n)
    p = np.vectorize(z_pvalue)(z)
    return float(np.mean((p < alpha).any(axis=1)))


def false_discovery(prior, pw, alpha=0.05):
    """检验的想法里有 prior 比例是真的；真的那些以 pw 的概率显著，假的以 alpha 的概率显著。显著结果里假的占多少？"""
    false_pos = (1 - prior) * alpha
    true_pos = prior * pw
    return false_pos / (false_pos + true_pos)


if __name__ == "__main__":
    print(binom_pvalue(9, 10), binom_pvalue(9, 10, side="greater"), 22 / 1024)
    p0 = simulate(0.0, 25, 20000, 1); p1 = simulate(0.5, 25, 20000, 2)
    print(histogram(p0), histogram(p1), np.mean(p1 < 0.05), power(0.5, 25))
    print(hacking(20, 25, 5000, 3), 1 - 0.95 ** 20)
    print(false_discovery(0.1, 0.8))
