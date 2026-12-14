"""第 15 题：改一个参数回测变好了，是真的还是噪声。所有数字都可以用这里的函数复现。"""
from math import comb, erf, sqrt

import numpy as np


def sign_test_p(k, n, two_sided=False):
    """n 个月里至少 k 个月变好的概率（每个月变好、变差各一半，互相独立）。"""
    p = sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n
    return min(1.0, 2 * p) if two_sided else p


def norm_sf(z):
    """标准正态的右尾概率 P(Z > z)。"""
    return 0.5 * (1 - erf(z / sqrt(2)))


def t_of_improvement(frac, sharpe_annual, days, rho, days_per_year=252):
    """总 PnL 提高 frac（比如 0.04）时，差值的 t 统计量。
    两个版本每天的 PnL 标准差相同、相关系数 rho；差值每天的标准差是 σ·sqrt(2(1-rho))。"""
    sr_daily = sharpe_annual / sqrt(days_per_year)
    return frac * sr_daily * sqrt(days) / sqrt(2 * (1 - rho))


def simulate_null(n_sims, days=168, months=8, sharpe_annual=2.0, rho=0.99, seed=0):
    """零假设：新旧两个版本真实期望完全一样，只是噪声不同。
    返回每次模拟的（变好的月数，总 PnL 的提高占旧版本期望总 PnL 的比例）。"""
    rng = np.random.default_rng(seed)
    mu = sharpe_annual / sqrt(252)                       # 每天的期望，单位是每天的标准差
    a = rng.standard_normal((n_sims, days))
    b = rho * a + sqrt(1 - rho ** 2) * rng.standard_normal((n_sims, days))
    old, new = mu + a, mu + b
    edges = np.linspace(0, days, months + 1).astype(int)
    m_old = np.add.reduceat(old, edges[:-1], axis=1)
    m_new = np.add.reduceat(new, edges[:-1], axis=1)
    better = (m_new > m_old).sum(axis=1)
    improve = (new.sum(axis=1) - old.sum(axis=1)) / (mu * days)   # 相对于旧版本的期望总 PnL
    return better, improve


def best_of_n_noise(n_params, n_sims=20000, seed=1):
    """试了 n_params 个参数值、全是噪声（每个的 t 统计量都是标准正态）时，最好那个的 t 值的分布。"""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_sims, n_params)).max(axis=1)


def var_of_mean(T, N, s_common, s_idio):
    """T 天、N 只股票，每只股票每天 PnL 差 = 当天共同部分 + 个股部分。返回"平均每只每天的 PnL 差"的方差。"""
    return s_common ** 2 / T + s_idio ** 2 / (N * T)


def simulate_time_vs_universe(T, N, s_common, s_idio, n_sims=4000, seed=2):
    """模拟检验 var_of_mean：直接生成数据，算样本均值的方差。"""
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((n_sims, T, 1)) * s_common
    e = rng.standard_normal((n_sims, T, N)) * s_idio
    return (c + e).mean(axis=(1, 2)).var()


def days_needed(frac, sharpe_annual, rho, t_target=2.0, days_per_year=252):
    """要让 frac 的改进达到 t_target，需要多少天：t 和 √T 成正比，T = T₀ (t_target / t₀)²。"""
    t1 = t_of_improvement(frac, sharpe_annual, 1, rho, days_per_year)
    return (t_target / t1) ** 2


def t_absolute(extra_return, sd_diff_daily, days):
    """4% 读成"8 个月多赚 4 个百分点的收益率"时：每天差值均值 extra/days，标准差 sd，t = 均值 / (sd/√days)。"""
    return (extra_return / days) / (sd_diff_daily / days ** 0.5)
