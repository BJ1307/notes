"""判断别人 alpha 时用到的三个数：多重检验下最好 t 值的期望、组合 Sharpe、重叠样本让 t 值虚高。只用来核对页面里的手算。"""
from statistics import NormalDist

import numpy as np

PHI = NormalDist()


def expected_max_sim(M, sims=200_000, seed=0):
    """M 个独立标准正态里最大的那个的期望（模拟）。"""
    rng = np.random.default_rng(seed)
    return float(rng.standard_normal((sims, M)).max(axis=1).mean())


def blom(M):
    """Blom 近似：E[max] ≈ Φ⁻¹((M − 0.375)/(M + 0.25))。"""
    return PHI.inv_cdf((M - 0.375) / (M + 0.25)) if M > 1 else 0.0


def bonferroni_t(M, alpha=0.05):
    """试了 M 个，单侧检验、整体误报率控制在 alpha 时 t 值要超过多少。"""
    return PHI.inv_cdf(1 - alpha / M)


def combined_sharpe(s1, s2, rho):
    """两个收益流按最优比例组合后的最大 Sharpe。"""
    return float(np.sqrt((s1 ** 2 + s2 ** 2 - 2 * rho * s1 * s2) / (1 - rho ** 2)))


def overlap_false_positive(h=5, T=500, reps=20_000, seed=0):
    """每天算一次 h 天的未来收益（互相重叠），收益其实全是噪声；按独立样本算 t 值，|t| > 1.96 的比例。"""
    rng = np.random.default_rng(seed)
    r = rng.standard_normal((reps, T + h - 1))
    c = np.cumsum(np.concatenate([np.zeros((reps, 1)), r], axis=1), axis=1)
    o = c[:, h:] - c[:, :-h]
    t = o.mean(axis=1) / (o.std(axis=1, ddof=1) / np.sqrt(T))
    return float((np.abs(t) > 1.96).mean()), 2 * (1 - PHI.cdf(1.96 / np.sqrt(h)))
