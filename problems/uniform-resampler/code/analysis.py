"""讲义里所有"精确误差"计算用到的工具。

不一个个喂样本，而是直接拿到 k 个格子的计数，然后精确算出
"按 p_j = n_min / n_j 筛选后，留下样本的密度"，再和均匀分布比较。
这样测到的是算法本身的误差，不混入"用有限个留下样本去检验"的噪声。
"""
import numpy as np

# 测试分布：f(x) = (1 + 3x) / 2.5，定义在 [0, 1] 上；F 是它的累积分布函数（CDF）
F = lambda x: (x + 1.5 * x**2) / 2.5
f = lambda x: (1 + 3 * x) / 2.5
LOG_RATIO = np.log(f(1.0) / f(0.0))        # ln(f_max / f_min) = ln 4
BIAS_CONST = LOG_RATIO / 8                 # 偏差 TV ≈ BIAS_CONST / k ≈ 0.173 / k
NOISE_CONST = 0.42                         # 噪声 TV ≈ 0.42 * sqrt(k / N)（这个 f 下拟合出的常数）

G = 2**18                                  # 在 26 万个网格点上数值积分
_xs = (np.arange(G) + 0.5) / G
_fx = f(_xs)


def bin_probs(k):
    """每个格子的真实概率 P_j。"""
    return np.diff(F(np.linspace(0, 1, k + 1)))


def kept_density(k, counts):
    """给定各格计数，返回 (网格点, 留下样本的密度, 接受率)。密度 1 表示完美均匀。"""
    counts = np.asarray(counts, dtype=float)
    P = bin_probs(k)
    p = counts.min() / counts               # 每格的留下概率
    acc = (P * p).sum()                     # 接受率 = sum_j P_j * p_j
    w = P * p / acc                         # 每格留下的质量（份额）
    j = np.minimum((_xs * k).astype(int), k - 1)
    g = w[j] * _fx / P[j]                   # 格子内部的形状仍然跟着 f 走
    return _xs, g, acc


def errors(k, counts):
    """返回 (TV, KS, 接受率)。有空格子时什么都留不下，返回 nan。"""
    counts = np.asarray(counts)
    if counts.min() == 0:
        return np.nan, np.nan, 0.0
    _, g, acc = kept_density(k, counts)
    tv = 0.5 * np.abs(g - 1).mean()
    cdf = np.cumsum(g) / G
    ks = np.abs(cdf - (np.arange(G) + 1) / G).max()
    return tv, ks, acc


def pure_bias(k):
    """N 无穷大时（计数完全准确）只剩偏差。"""
    return errors(k, bin_probs(k) * 1e12)


def simulate(k, N, reps, rng):
    """用多项分布一次抽出 N 个样本后的计数，重复 reps 次，返回误差数组 (reps, 3)。"""
    P = bin_probs(k)
    return np.array([errors(k, rng.multinomial(N, P)) for _ in range(reps)])
