"""第 6、7 题的线性代数写法：任意 n 个风险资产，一律用向量和矩阵。

记号（全部是列向量 / 矩阵）：
    mu     期望收益向量 (μ_1, ..., μ_n)
    Sigma  协方差矩阵 Σ，Σ_ij = Cov(R_i, R_j)，对角线是方差
    rf     无风险利率
    m      超额收益向量 m = mu − rf·1
    w      权重向量，w_i = 投在第 i 个资产上的财富比例
    1      全是 1 的向量；1ᵀw = 权重之和

三个核心结论（推导见讲义）：
    最小方差（全额投资 1ᵀw = 1）：w = Σ⁻¹1 / (1ᵀΣ⁻¹1)，方差 = 1 / (1ᵀΣ⁻¹1)
    最大 Sharpe（切点组合）：       w ∝ Σ⁻¹m，最大 Sharpe = √(mᵀΣ⁻¹m)
    均值-方差效用 E − λ/2·Var：     w = Σ⁻¹m / λ，剩下 1 − 1ᵀw 放现金
"""
import numpy as np


def cov_matrix(sd, corr):
    """由波动率向量和相关系数矩阵拼出协方差矩阵：Σ = D·R·D，D 是把波动率放在对角线上的矩阵。"""
    D = np.diag(sd)                       # D = diag(σ_1, ..., σ_n)
    return D @ np.asarray(corr, float) @ D  # Σ_ij = σ_i·ρ_ij·σ_j


def inv2(S):
    """2×2 矩阵求逆的手算公式：[[a, b], [c, d]]⁻¹ = 1/(ad − bc) · [[d, −b], [−c, a]]。"""
    (a, b), (c, d) = S                    # 拆出四个元素
    det = a * d - b * c                   # 行列式；为 0 时不可逆（两个资产完全相关）
    return np.array([[d, -b], [-c, a]]) / det  # 主对角线对调，副对角线变号，再除以行列式


def port_stats(w, mu, Sigma, rf=0.0):
    """组合的期望、方差、波动率、Sharpe：E = wᵀμ + (1 − 1ᵀw)·rf，Var = wᵀΣw。"""
    w = np.asarray(w, float)
    mean = w @ mu + (1 - w.sum()) * rf    # 没投出去的 1 − 1ᵀw 放在无风险资产上
    var = w @ Sigma @ w                   # 二次型 wᵀΣw：所有 w_i·w_j·Σ_ij 的总和
    sd = np.sqrt(var)
    return dict(mean=mean, var=var, sd=sd, sharpe=(mean - rf) / sd)


def min_variance(Sigma):
    """全额投资下方差最小的组合。拉格朗日条件 2Σw = η·1 ⇒ w ∝ Σ⁻¹1，再除以总和让权重加起来等于 1。"""
    ones = np.ones(len(Sigma))
    z = np.linalg.solve(Sigma, ones)      # z = Σ⁻¹1；用 solve 解方程 Σz = 1，比先求逆再相乘更稳
    w = z / z.sum()                       # z.sum() = 1ᵀΣ⁻¹1
    return w, 1.0 / z.sum()               # 最小方差正好等于 1 / (1ᵀΣ⁻¹1)


def tangency(mu, Sigma, rf=0.0):
    """最大 Sharpe 组合。z = Σ⁻¹m 是"方向"，Sharpe 和仓位大小无关，所以除以总和变成全额投资的权重。

    注意：如果 1ᵀz < 0，"除以总和"会把方向反过来（得到的是 Sharpe 最小的全额投资组合）；这时最大 Sharpe 的方向仍是 z 本身。
    """
    m = np.asarray(mu, float) - rf        # 超额收益向量
    z = np.linalg.solve(Sigma, m)         # z = Σ⁻¹m
    best = np.sqrt(m @ z)                 # 最大 Sharpe = √(mᵀΣ⁻¹m)（柯西-施瓦茨不等式取等号）
    return z / z.sum(), z, best


def mean_variance(mu, Sigma, rf, lam):
    """最大化 E − λ/2·Var（可以借贷现金）：梯度 m − λΣw = 0 ⇒ w = Σ⁻¹m / λ。"""
    m = np.asarray(mu, float) - rf
    w = np.linalg.solve(Sigma, m) / lam   # 每个风险资产的权重
    return w, 1.0 - w.sum()               # 第二个返回值是现金（负数表示借钱）


def risk_contributions(w, Sigma):
    """每个持仓对组合方差的贡献 RC_i = w_i·(Σw)_i，所有 RC_i 加起来正好是 wᵀΣw。"""
    w = np.asarray(w, float)
    return w * (Sigma @ w)
