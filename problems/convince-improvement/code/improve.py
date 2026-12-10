"""第 61 题：怎么让同事相信你对策略的改进是真的。

三个模拟：
  pnl_pair          旧策略和新策略的日收益：两者高度相关，新策略每天多 μ_d（差值的波动 σ_d 远小于各自的波动）
  power_paired_vs_unpaired  同样的数据，"各算各的再比"和"看差值序列"两种检验，各自有多大概率发现改进
  max_of_noise      试了 M 个其实毫无改进的版本，挑出最好的那个，它的 t 统计量有多大（选择偏差）
另有：所需天数公式、分块自助法给差值均值的置信区间、挑最好的版本后在留出数据上的表现。
随机数用 splitmix64 + Box–Muller，和 C++ 版本逐位相同。
"""
from math import erf, log, sqrt

import numpy as np

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)
TWO53 = 2.0 ** -53


def splitmix64(seed, n):
    """第 i 个随机数 = 把 seed + i·GOLDEN 搅拌三次（uint64 溢出就是对 2^64 取模）。"""
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        return z ^ (z >> np.uint64(31))


def normals(seed, n):
    """n 个标准正态数（Box–Muller）。"""
    o = splitmix64(seed, 2 * n)
    u1 = ((o[0::2] >> np.uint64(11)).astype(np.float64) + 1.0) * TWO53
    u2 = (o[1::2] >> np.uint64(11)).astype(np.float64) * TWO53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def Phi(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def pnl_pair(T, mu_a, sigma, mu_d, sigma_d, seed, reps=1):
    """旧策略 a_t = μ_a + σ z₁；新策略 b_t = a_t + μ_d + σ_d z₂。返回形状 (reps, T) 的 a 和 b（单位 bp）。"""
    z = normals(seed, 2 * reps * T).reshape(2, reps, T)
    a = mu_a + sigma * z[0]
    b = a + mu_d + sigma_d * z[1]
    return a, b


def paired_t(a, b):
    """差值序列 d = b − a 的 t 统计量：mean(d) / (sd(d)/√T)。沿最后一维计算。"""
    d = b - a
    T = d.shape[-1]
    return d.mean(axis=-1) / (d.std(axis=-1, ddof=1) / sqrt(T))


def unpaired_t(a, b):
    """把 a、b 当成两组互不相关的样本：(mean b − mean a) / √(var a/T + var b/T)。忽略了两者高度相关。"""
    T = a.shape[-1]
    return (b.mean(axis=-1) - a.mean(axis=-1)) / np.sqrt((a.var(axis=-1, ddof=1) + b.var(axis=-1, ddof=1)) / T)


def power_paired_vs_unpaired(T, mu_d, sigma, sigma_d, reps, seed, z_crit=1.96):
    """重复 reps 次：两种检验各自 t > 1.96 的比例（单侧看"新的更好"）。"""
    a, b = pnl_pair(T, 1.0, sigma, mu_d, sigma_d, seed, reps)
    return float(np.mean(paired_t(a, b) > z_crit)), float(np.mean(unpaired_t(a, b) > z_crit))


def days_needed(mu_d, sd, z_alpha=1.96, z_beta=0.8416):
    """要以 5% 显著性、80% 检验力发现每天 μ_d 的改进，需要 T = ((z_α + z_β)·sd / μ_d)² 天。
    配对时 sd = σ_d；不配对时 sd = √2·σ（两个独立均值相减）。"""
    return ((z_alpha + z_beta) * sd / mu_d) ** 2


def max_of_noise(M, T, reps, seed):
    """M 个版本相对旧策略都没有真改进（差值序列是纯噪声），每次挑 t 最大的。返回 reps 个最大 t。
    每次重复用种子 seed + r 单独生成，省内存。"""
    out = np.empty(reps)
    for r in range(reps):
        d = normals(seed + r, M * T).reshape(M, T)
        t = d.mean(axis=1) / (d.std(axis=1, ddof=1) / sqrt(T))
        out[r] = t.max()
    return out


def expected_max_normal(M):
    """M 个独立标准正态的最大值的期望近似（Bailey–López de Prado 用的公式），M = 1 时为 0。"""
    if M == 1:
        return 0.0
    g = 0.5772156649
    from statistics import NormalDist
    q = NormalDist().inv_cdf
    return (1 - g) * q(1 - 1 / M) + g * q(1 - 1 / (M * np.e))


def select_then_holdout(M, T_in, T_out, true_best, reps, seed):
    """M 个版本，其中第 0 个有真改进 true_best（以差值序列的每日均值计，σ_d = 1），其余为 0。
    在前 T_in 天挑 t 最大的，再看它在后 T_out 天的平均差值。返回 (样本内被选中者的均值, 留出期的均值, 选中真改进的比例)。"""
    d = normals(seed, reps * M * (T_in + T_out)).reshape(reps, M, T_in + T_out)
    d[:, 0, :] += true_best
    ins, out = d[:, :, :T_in], d[:, :, T_in:]
    pick = np.argmax(ins.mean(axis=-1), axis=1)                  # σ 都一样，按均值挑等价于按 t 挑
    r = np.arange(reps)
    return float(ins.mean(axis=-1)[r, pick].mean()), float(out.mean(axis=-1)[r, pick].mean()), float(np.mean(pick == 0))


def block_bootstrap_ci(d, block, B, seed, level=0.95):
    """移动分块自助法：每次随机抽 T/block 个长度为 block 的连续块拼起来，算均值；取分位数做置信区间。
    分块是为了保留差值序列里的自相关。"""
    T = len(d)
    k = int(np.ceil(T / block))
    starts = (splitmix64(seed, B * k) % np.uint64(T - block + 1)).astype(np.int64).reshape(B, k)
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :T]
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


if __name__ == "__main__":
    print("需要的天数：配对", round(days_needed(0.5, 2.0)), " 不配对", round(days_needed(0.5, sqrt(2) * 10.0)))
    print("T = 250 时的检验力（配对, 不配对）:", power_paired_vs_unpaired(250, 0.5, 10.0, 2.0, 2000, 1))
    mx = max_of_noise(100, 250, 2000, 2)
    print("100 个无效版本里最好的 t：平均", round(mx.mean(), 3), " 公式", round(expected_max_normal(100), 3))
    print("挑最好再留出:", select_then_holdout(50, 250, 250, 0.1, 2000, 3))
