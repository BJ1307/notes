"""第 30 题：已知两个资产各自的 Sharpe（S1、S2）和相关系数 ρ，组合起来最大的 Sharpe 是多少。

结论：S*² = (S1² + S2² − 2ρ·S1·S2) / (1 − ρ²) = S1² + IR²，IR = (S2 − ρ·S1) / √(1 − ρ²)。
答案只和两个 Sharpe、相关系数有关，和波动率无关：可以加减杠杆，波动率大小只影响"每个资产买多少钱"。

记号：
    s      Sharpe 向量 (S1, S2, ...)
    R      相关系数矩阵
    x      "风险仓位"：x_i = w_i·σ_i（每个资产贡献的波动率，按金额 w_i 乘以它自己的波动率 σ_i）
"""
import numpy as np


def max_sharpe(s, R):
    """n 个资产的一般形式：S*² = sᵀR⁻¹s，最优风险仓位 x ∝ R⁻¹s。"""
    s = np.asarray(s, float)
    x = np.linalg.solve(np.asarray(R, float), s)   # x = R⁻¹s
    return float(np.sqrt(s @ x)), x                # S* = √(sᵀR⁻¹s)


def max_sharpe_two(s1, s2, rho):
    """两个资产的闭式解（要求 |ρ| < 1）。"""
    return float(np.sqrt((s1 ** 2 + s2 ** 2 - 2 * rho * s1 * s2) / (1 - rho ** 2)))


def info_ratio(s1, s2, rho):
    """资产 2 对资产 1 回归后剩下的 alpha 部分的 Sharpe（信息比率）：(S2 − ρ·S1) / √(1 − ρ²)。"""
    return (s2 - rho * s1) / np.sqrt(1 - rho ** 2)


def risk_weights_two(s1, s2, rho):
    """最优风险仓位 x ∝ R⁻¹s = (S1 − ρS2, S2 − ρS1) / (1 − ρ²)，再缩放成两者绝对值之和为 1，方便比较。"""
    x = np.array([s1 - rho * s2, s2 - rho * s1]) / (1 - rho ** 2)
    return x / np.abs(x).sum()


def dollar_weights_two(s1, s2, rho, sd1, sd2):
    """换算成金额：w_i = x_i / σ_i（波动率大的资产买得少），再缩放成总金额（绝对值之和）为 1，正负号保持不变。

    不用"两者之和为 1"来缩放：要做空其中一个时，和可能是负数，除以它会把整个组合的方向反过来。
    """
    x = risk_weights_two(s1, s2, rho)
    w = x / np.array([sd1, sd2])
    return w / np.abs(w).sum()


def long_only_two(s1, s2, rho):
    """不许做空时的最大 Sharpe：如果无约束最优解要做空某一个（S2 < ρ·S1 或 S1 < ρ·S2），就只买另一个。"""
    if s2 < rho * s1:
        return float(s1)
    if s1 < rho * s2:
        return float(s2)
    return max_sharpe_two(s1, s2, rho)


def sharpe_of_mix(theta, s1, s2, rho):
    """风险仓位 (x1, x2) = (cos θ, sin θ) 的组合 Sharpe：超额收益 / 波动率。

    超额收益 = x1·S1 + x2·S2（x_i 个单位的波动率，每个单位赚 S_i），
    方差 = x1² + x2² + 2ρ·x1·x2（两个"单位波动率"的资产，相关系数 ρ）。
    """
    x1, x2 = np.cos(theta), np.sin(theta)
    return (x1 * s1 + x2 * s2) / np.sqrt(x1 ** 2 + x2 ** 2 + 2 * rho * x1 * x2)


def grid_max(s1, s2, rho, n=200001, long_only=False):
    """暴力搜索：把方向角 θ 扫一圈（或者只扫第一象限 = 不许做空），取 Sharpe 最大的。"""
    hi = np.pi / 2 if long_only else 2 * np.pi
    th = np.linspace(0, hi, n)
    v = sharpe_of_mix(th, s1, s2, rho)
    k = int(np.argmax(v))
    return float(v[k]), float(th[k])


def simulate(s1, s2, rho, sd1, sd2, years=40, seed=0):
    """按年化 Sharpe、波动率、相关系数模拟日收益，返回 (日收益矩阵, 年化后的样本 Sharpe)。"""
    rng = np.random.default_rng(seed)
    T = 252 * years
    sd_d = np.array([sd1, sd2]) / np.sqrt(252)                 # 日波动率
    mu_d = np.array([s1 * sd1, s2 * sd2]) / 252                # 日超额收益 = 年化 Sharpe × 年化波动率 / 252
    C = np.array([[1, rho], [rho, 1]]) * np.outer(sd_d, sd_d)  # 日协方差矩阵
    r = rng.multivariate_normal(mu_d, C, size=T)
    sr = r.mean(0) / r.std(0, ddof=1) * np.sqrt(252)
    return r, sr
