"""第 16 题：15 分钟的 alpha 该交易多少。单位约定：收益率、波动率都用小数（1 bp = 1e-4），仓位 X 用美元。"""
from math import sqrt

import numpy as np
from scipy.optimize import brentq

BP = 1e-4


def horizon_vol(sigma, h_from, h_to):
    """随机游走：方差和时间成正比，所以波动率和时间的平方根成正比。"""
    return sigma * sqrt(h_to / h_from)


def x_mean_var(mu, sigma, lam):
    """不计成本：max X·mu - lam/2·X²·sigma²，最优 X = mu / (lam·sigma²)。"""
    return mu / (lam * sigma ** 2)


def x_linear_cost(mu, c, sigma, lam):
    """每交易 1 美元固定花 c（半个价差 + 手续费）：只有 |mu| > c 才交易，X = (|mu| - c)/(lam·sigma²)，方向和 mu 相同。"""
    edge = abs(mu) - c
    return 0.0 if edge <= 0 else np.sign(mu) * edge / (lam * sigma ** 2)


def impact_cost(X, sigma_d, V, eta):
    """平方根冲击下交易 X 美元的总成本：每 1 美元的冲击 eta·sigma_d·sqrt(X/V)，乘以 X。"""
    return eta * sigma_d * X * sqrt(X / V)


def objective(X, mu, c, sigma, lam, sigma_d, V, eta):
    """期望收益 - 固定成本 - 冲击成本 - 风险惩罚（单位：美元）。"""
    return X * (mu - c) - impact_cost(X, sigma_d, V, eta) - 0.5 * lam * X ** 2 * sigma ** 2


def x_optimal(mu, c, sigma, lam, sigma_d, V, eta):
    """解一阶条件 mu - c - 1.5·eta·sigma_d·sqrt(X/V) - lam·sigma²·X = 0。左边随 X 单调递减，所以根唯一。"""
    edge = mu - c
    if edge <= 0:
        return 0.0
    g = lambda X: edge - 1.5 * eta * sigma_d * sqrt(X / V) - lam * sigma ** 2 * X
    hi = V * (edge / (1.5 * eta * sigma_d)) ** 2            # lam = 0 时的解，是有风险惩罚时的上界
    return brentq(g, 0.0, hi) if lam > 0 else hi


def lambda_for_target_vol(sharpe, target_vol):
    """组合层面：最优组合 w = Σ⁻¹μ/λ 的波动率是 Sharpe/λ，所以要让组合波动率等于目标，λ = Sharpe / 目标波动率。"""
    return sharpe / target_vol


def latent_book_impact(Q, L, tick=1.0):
    """潜在订单簿：离现价第 k 个价位上挂着 L·k 的量（线性增加）。一口气买 Q，价格要往上吃多少个价位。"""
    depth, k, filled = 0.0, 0, 0.0
    while filled < Q:
        k += 1
        filled += L * k
    # 最后一档只吃了一部分：线性插值
    over = filled - Q
    return (k - over / (L * k)) * tick


def x_optimal_closed(mu, c, sigma, lam, sigma_d, V, eta):
    """令 u = √X，一阶条件变成 u 的二次方程 lam·sigma²·u² + 1.5·eta·sigma_d/√V·u − (mu − c) = 0，取正根。"""
    e = mu - c
    if e <= 0:
        return 0.0
    a, b = lam * sigma ** 2, 1.5 * eta * sigma_d / sqrt(V)
    u = e / b if a == 0 else (-b + sqrt(b * b + 4 * a * e)) / (2 * a)
    return u * u


def impact_share(beta, edge=1.0, k=1.0):
    """每 1 美元的冲击是 k·X^beta（平方根定律 beta = 1/2）。不计风险时数值求最优 X，返回“最优点上每美元冲击 ÷ 优势”。
    理论值 1/(1 + beta)：平方根是 2/3，线性冲击是 1/2。"""
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(lambda X: -(edge * X - k * X ** (1 + beta)), bounds=(0, 1e6), method="bounded",
                          options={"xatol": 1e-12})
    return k * res.x ** beta / edge
