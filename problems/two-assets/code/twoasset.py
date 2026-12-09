"""第 7 题：两项风险资产 A、B 的最小方差、等风险贡献、最大 Sharpe。讲义里所有数字都由这里的函数算出。

记号：w = A 的权重，1 − w = B 的权重；c = Cov(A, B) = ρ·σ_A·σ_B。
"""
import numpy as np

MU_A, MU_B, S_A, S_B, RF = 0.06, 0.08, 0.10, 0.20, 0.02


def port(w, rho=0.0, mu_a=MU_A, mu_b=MU_B, s_a=S_A, s_b=S_B):
    """组合的期望、方差、标准差。"""
    w = np.asarray(w, float)
    c = rho * s_a * s_b
    mean = w * mu_a + (1 - w) * mu_b
    var = w ** 2 * s_a ** 2 + (1 - w) ** 2 * s_b ** 2 + 2 * w * (1 - w) * c
    return dict(mean=mean, var=var, sd=np.sqrt(var))


def sharpe(w, rho=0.0, rf=RF, **kw):
    p = port(w, rho, **kw)
    return (p["mean"] - rf) / p["sd"]


def minvar_weight(s_a=S_A, s_b=S_B, rho=0.0, lo=None, hi=None):
    """方差最小的 w = (σ_B² − c) / (σ_A² + σ_B² − 2c)。给了 lo/hi（比如禁止做空时 0 和 1）就截到范围里。"""
    c = rho * s_a * s_b
    w = (s_b ** 2 - c) / (s_a ** 2 + s_b ** 2 - 2 * c)
    if lo is not None:
        w = max(w, lo)
    if hi is not None:
        w = min(w, hi)
    return w


def risk_contrib(w, rho=0.0, s_a=S_A, s_b=S_B):
    """两个持仓对组合方差的贡献 w_i·(Σw)_i，两项相加正好等于组合方差。"""
    Sigma = np.array([[s_a ** 2, rho * s_a * s_b], [rho * s_a * s_b, s_b ** 2]])
    x = np.array([w, 1 - w])
    return x * (Sigma @ x)


def erc_weight(s_a=S_A, s_b=S_B):
    """两项资产时，风险贡献相等 ⇔ w·σ_A = (1 − w)·σ_B，和相关系数无关：w = σ_B / (σ_A + σ_B)。"""
    return s_b / (s_a + s_b)


def tangency(mu, Sigma, rf=RF):
    """最大 Sharpe 组合（全额投资）：权重 ∝ Σ⁻¹(μ − rf)，再除以总和。"""
    z = np.linalg.solve(Sigma, np.asarray(mu) - rf)
    return z / z.sum(), z


def tangency_two(rho=0.0, mu_a=MU_A, mu_b=MU_B, s_a=S_A, s_b=S_B, rf=RF):
    Sigma = np.array([[s_a ** 2, rho * s_a * s_b], [rho * s_a * s_b, s_b ** 2]])
    w, z = tangency([mu_a, mu_b], Sigma, rf)
    return w[0], z
