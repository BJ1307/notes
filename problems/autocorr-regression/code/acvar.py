"""第 8 题 A：收益有自相关时，样本方差的期望是多少。

主模型：边际分布 N(μ, σ²)，Corr(r_t, r_{t+h}) = ρ^h（就是平稳的高斯 AR(1)）。
"""
import numpy as np
from scipy.linalg import toeplitz


def ar1(T, n, rho, rng, mu=0.0, sigma=1.0):
    """T 条长度为 n 的平稳 AR(1) 序列：r_t − μ = ρ(r_{t−1} − μ) + √(1 − ρ²)·σ·ε_t，第一天直接从平稳分布开始。"""
    r = np.empty((T, n))
    r[:, 0] = rng.standard_normal(T)
    e = rng.standard_normal((T, n))
    for t in range(1, n):
        r[:, t] = rho * r[:, t - 1] + np.sqrt(1 - rho ** 2) * e[:, t]
    return mu + sigma * r


def from_acf(T, acf, rng):
    """任意给定自相关 acf = [1, ρ_1, ρ_2, ...]（长度 = n）的高斯序列，用协方差矩阵的 Cholesky 分解生成。"""
    C = toeplitz(acf)
    L = np.linalg.cholesky(C)
    return rng.standard_normal((T, len(acf))) @ L.T


def weighted_acf_sum(acf):
    """S = Σ_{h=1}^{n−1} (1 − h/n)·ρ_h：后面所有公式都只通过它依赖自相关。"""
    n = len(acf)
    h = np.arange(1, n)
    return float(np.sum((1 - h / n) * np.asarray(acf)[1:]))


def var_mean_factor(acf):
    """Var(样本均值) = (σ²/n)·[1 + 2S]，返回方括号里的倍数。独立时是 1。"""
    return 1 + 2 * weighted_acf_sum(acf)


def es2_ratio(acf):
    """E[s²] / σ² = 1 − 2S/(n − 1)。"""
    n = len(acf)
    return 1 - 2 * weighted_acf_sum(acf) / (n - 1)


def ar1_acf(n, rho):
    return rho ** np.arange(n)


def estimators(R, mu):
    """三个估计量：除以 n 且用样本均值、除以 n − 1 且用样本均值、除以 n 且用真实均值。R 的形状 (T, n)。"""
    n = R.shape[1]
    dev = R - R.mean(axis=1, keepdims=True)
    return dict(div_n=(dev ** 2).sum(1) / n, div_n1=(dev ** 2).sum(1) / (n - 1), true_mu=((R - mu) ** 2).mean(1))


def sum_var_ratio(acf):
    """k 天累计收益的方差 / (k·σ²) = 1 + 2·Σ_{h=1}^{k−1}(1 − h/k)ρ_h：就是"方差比"，和 var_mean_factor 是同一个数。"""
    return var_mean_factor(acf)
