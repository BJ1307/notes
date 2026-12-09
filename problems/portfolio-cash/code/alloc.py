"""第 6 题：风险资产与现金之间怎样配置。讲义里所有数字都由这里的函数算出。

记号：mu = 风险资产 M 的期望收益，sigma = 它的标准差，rf = 无风险收益，w = 投在 M 上的比例。
"""
import numpy as np
from scipy.optimize import minimize_scalar

MU, SIGMA, RF = 0.08, 0.20, 0.02


def port(w, mu=MU, sigma=SIGMA, rf=RF):
    """组合 R_p = w·R_M + (1 − w)·rf 的期望、超额期望、方差、标准差、Sharpe。"""
    w = np.asarray(w, float)
    mean = rf + w * (mu - rf)
    excess = w * (mu - rf)
    var = w ** 2 * sigma ** 2
    sd = np.abs(w) * sigma
    sharpe = np.where(sd > 0, excess / np.where(sd > 0, sd, 1), np.nan)
    return dict(mean=mean, excess=excess, var=var, sd=sd, sharpe=sharpe)


def utility(w, lam, mu=MU, sigma=SIGMA, rf=RF):
    """均值-方差效用 U(w) = E[R_p] − (λ/2)·Var(R_p)。"""
    p = port(w, mu, sigma, rf)
    return p["mean"] - lam / 2 * p["var"]


def mv_weight(lam, mu=MU, sigma=SIGMA, rf=RF, w_max=None):
    """最优权重 w* = (mu − rf) / (λ·σ²)；w_max 不为空时，超过上限就取上限（目标是开口向下的抛物线）。"""
    w = (mu - rf) / (lam * sigma ** 2)
    return min(w, w_max) if w_max is not None else w


def horizon(w, T, mu=MU, sigma=SIGMA, rf=RF):
    """T 年、各年独立同分布、每年同样的资金基数：各年收益之和的期望、方差、标准差、Sharpe（用超额收益）。"""
    p = port(w, mu, sigma, rf)
    return dict(mean=T * p["mean"], excess=T * p["excess"], var=T * p["var"], sd=np.sqrt(T) * p["sd"],
                sharpe=np.sqrt(T) * p["sharpe"])


def simulate_sum(w, T, n, rng, mu=MU, sigma=SIGMA, rf=RF):
    """模拟 n 次 T 年各年收益之和（M 的年收益取正态）。"""
    R = rng.normal(mu, sigma, (n, T))
    return (w * R + (1 - w) * rf).sum(axis=1)


# ---------------------------------------------------------------- 复利财富与对数效用
DISTS = {
    "对数正态（1 + R 服从对数正态）": "lognormal",                       # 单年最多亏光，不会亏超过 100%
    "两点对称：+28% 或 −12%": (np.array([0.28, -0.12]), np.array([0.5, 0.5])),
    "两点偏斜：+14.7%（九成）或 −52%（一成）": (np.array([0.08 + 0.2 * np.sqrt(0.1 / 0.9), 0.08 - 0.2 * np.sqrt(0.9 / 0.1)]),
                                         np.array([0.9, 0.1])),
}


def expected_log_growth(w, dist, mu=MU, sigma=SIGMA, rf=RF):
    """E[ln(1 + R_p)]，R_p = rf + w·(R_M − rf)。任何一种情况下 1 + R_p ≤ 0（破产）就返回 −∞。"""
    if isinstance(dist, str) and dist == "lognormal":
        if w > 1:                                                    # 借钱加杠杆：1 + R 可以任意接近 0，破产概率 > 0
            return -np.inf
        s2 = np.log(1 + (sigma / (1 + mu)) ** 2)                     # 让 1 + R 的均值是 1 + mu、标准差是 sigma
        m = np.log(1 + mu) - s2 / 2
        x, wt = np.polynomial.hermite_e.hermegauss(80)               # 标准正态的求积节点和权重
        vals, probs = np.exp(m + np.sqrt(s2) * x) - 1, wt / wt.sum()
    else:
        vals, probs = dist
    gross = 1 + rf + w * (vals - rf)
    if np.any(gross <= 0):
        return -np.inf
    return float(np.sum(probs * np.log(gross)))


def log_optimal_weight(dist, mu=MU, sigma=SIGMA, rf=RF):
    """数值求使 E[ln(1 + R_p)] 最大的 w（在不会破产的范围内）。"""
    hi = 1.0 if isinstance(dist, str) else 5.0
    if not isinstance(dist, str):                                     # 不能让任何一种情况破产
        vals, _ = dist
        lo_ret = vals.min()
        if lo_ret < rf:
            hi = min(hi, (1 + rf) / (rf - lo_ret) - 1e-9)
    obj = lambda w: -max(expected_log_growth(w, dist, mu, sigma, rf), -1e6)   # 破产记成一个很大的惩罚
    res = minimize_scalar(obj, bounds=(-1, hi), method="bounded",
                          options={"xatol": 1e-7})
    return res.x


def check_moments(dist):
    vals, probs = dist
    m = np.sum(probs * vals)
    return m, np.sqrt(np.sum(probs * (vals - m) ** 2))
