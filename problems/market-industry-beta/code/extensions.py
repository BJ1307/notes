"""拓展：收缩的均方误差、beta = ρ σ_i / σ_m 的拆分、多日收益缓解不同步交易。"""
import numpy as np


def shrink_mse(se, prior_sd):
    """真值 β ~ N(μ, prior_sd²)，估计 β̂ = β + N(0, se²)。返回 (OLS 的均方误差, 最优收缩的均方误差, 权重 w)。"""
    w = prior_sd ** 2 / (prior_sd ** 2 + se ** 2)
    return se ** 2, w * se ** 2, w


def shrink_mse_sim(se, prior_sd, n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    beta = 1.0 + prior_sd * rng.normal(size=n)
    est = beta + se * rng.normal(size=n)
    w = prior_sd ** 2 / (prior_sd ** 2 + se ** 2)
    return float(((est - beta) ** 2).mean()), float(((w * est + (1 - w) * 1.0 - beta) ** 2).mean())


def rho_sigma_beta(r, m):
    """β = ρ · σ_r / σ_m：相关系数乘以波动之比。同一个窗口时和 OLS 斜率完全相等。"""
    return np.corrcoef(r, m)[0, 1] * r.std(ddof=1) / m.std(ddof=1)


def multi_day_beta(r, m, k):
    """把日收益加成不重叠的 k 日收益再回归。不活跃股票（今天只反映 θ，剩下的明天反映）的偏差从 θ 缩小到 1 - (1-θ)/k。"""
    T = len(r) // k * k
    R = r[:T].reshape(-1, k).sum(1); M = m[:T].reshape(-1, k).sum(1)
    Mc = M - M.mean()
    return float(Mc @ (R - R.mean()) / (Mc @ Mc))
