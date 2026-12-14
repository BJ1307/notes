"""拓展：股票之间有相关时 IC 噪声的下限；检测信号衰减要多少数据。"""
import numpy as np
from scipy.stats import norm


def ic_sd_equicorr(N, rho_s, rho_r):
    """信号之间两两相关 rho_s、收益之间两两相关 rho_r（两者独立、零均值、方差 1）时，
    IC ≈ (1/N) Σ s_i r_i 的标准差：sqrt(1/N + (N-1)/N · rho_s · rho_r)。"""
    return np.sqrt(1 / N + (N - 1) / N * rho_s * rho_r)


def ic_sd_equicorr_sim(N, rho_s, rho_r, T=4000, seed=0):
    """直接模拟：每天信号 = √rho_s·公共 + √(1-rho_s)·个股，收益同理；IC 用 (1/N)Σ s r（不做截面去均值）。"""
    rng = np.random.default_rng(seed)
    s = np.sqrt(rho_s) * rng.normal(size=(T, 1)) + np.sqrt(1 - rho_s) * rng.normal(size=(T, N))
    r = np.sqrt(rho_r) * rng.normal(size=(T, 1)) + np.sqrt(1 - rho_r) * rng.normal(size=(T, N))
    return float((s * r).mean(1).std(ddof=1))


def decay_days(drop, sd, c=1.96, power=0.8):
    """前后两半各 n 天，检验后一半的平均 IC 比前一半低 drop。差的标准误 sd·sqrt(2/n)，
    n = 2((c + z) sd / drop)^2，总天数 2n。"""
    n = 2 * ((c + norm.ppf(power)) * sd / drop) ** 2
    return 2 * n


def decay_power_sim(ic1, ic2, sd, n_half, reps=4000, seed=0, c=1.96):
    rng = np.random.default_rng(seed)
    a = rng.normal(ic1, sd, (reps, n_half)); b = rng.normal(ic2, sd, (reps, n_half))
    t = (a.mean(1) - b.mean(1)) / np.sqrt(a.var(1, ddof=1) / n_half + b.var(1, ddof=1) / n_half)
    return float((t > c).mean())
