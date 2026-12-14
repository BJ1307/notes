"""OLS 的假设各保证什么（无偏、方差公式、覆盖率），以及自变量高度相关时系数的不稳定和岭回归的收缩。只用来核对页面里的推导。"""
import math

import numpy as np


def ols_fit(X, y):
    """系数、经典标准误（假设同方差）和稳健标准误（White）。"""
    n, p = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    b = xtx_inv @ X.T @ y
    e = y - X @ b
    s2 = e @ e / (n - p)
    se = np.sqrt(np.diag(s2 * xtx_inv))
    meat = (X * e[:, None] ** 2).T @ X
    se_rob = np.sqrt(np.diag(xtx_inv @ meat @ xtx_inv) * n / (n - p))
    return b, se, se_rob


def scenario(name, n, rng, beta=1.0):
    """一份样本：y = 1 + beta·x + 误差（或者有遗漏变量）。返回 (X, y)。"""
    x = rng.normal(0, 1, n)
    if name == "全部成立":
        eps = rng.normal(0, 1, n)
    elif name == "异方差":
        eps = rng.normal(0, 1, n) * np.sqrt(0.2 + 1.6 * x ** 2) / math.sqrt(1.8)
    elif name == "误差不正态":
        eps = rng.standard_t(3, n) / math.sqrt(3.0)
    elif name == "遗漏变量":
        z = 0.7 * x + rng.normal(0, math.sqrt(1 - 0.49), n)
        eps = 0.5 * z + rng.normal(0, math.sqrt(0.75), n)
    else:
        raise ValueError(name)
    X = np.column_stack([np.ones(n), x])
    return X, 1.0 + beta * x + eps


SCENARIOS = ["全部成立", "误差不正态", "异方差", "遗漏变量"]


def monte_carlo(name, n=50, reps=4000, seed=0):
    """斜率的平均、真实标准差、经典标准误的平均、稳健标准误的平均、经典 95% 区间和稳健区间的覆盖率。"""
    rng = np.random.default_rng(seed)
    bs, ses, sers = [], [], []
    for _ in range(reps):
        X, y = scenario(name, n, rng)
        b, se, ser = ols_fit(X, y)
        bs.append(b[1]); ses.append(se[1]); sers.append(ser[1])
    bs, ses, sers = map(np.array, (bs, ses, sers))
    t = 2.0106  # t 分布 48 个自由度的 97.5% 分位数
    cov = np.mean(np.abs(bs - 1.0) <= t * ses)
    cov_r = np.mean(np.abs(bs - 1.0) <= t * sers)
    return {"mean": bs.mean(), "sd": bs.std(ddof=1), "se": ses.mean(), "se_rob": sers.mean(), "cover": cov, "cover_rob": cov_r}


def gauss_markov_check(n=30, reps=20000, seed=1):
    """另一个线性无偏估计：只用 x 最小和最大的那两个点的连线斜率。比较它和 OLS 的方差。"""
    rng = np.random.default_rng(seed)
    x = np.sort(rng.normal(0, 1, n))
    X = np.column_stack([np.ones(n), x])
    ols_v, two_v = [], []
    for _ in range(reps):
        y = 1 + x + rng.normal(0, 1, n)
        ols_v.append(np.linalg.lstsq(X, y, rcond=None)[0][1])
        two_v.append((y[-1] - y[0]) / (x[-1] - x[0]))
    theory_ols = 1 / np.sum((x - x.mean()) ** 2)
    theory_two = 2 / (x[-1] - x[0]) ** 2
    return np.var(ols_v), theory_ols, np.var(two_v), theory_two


def correlated_design(n, r, rng):
    """两列标准化、样本相关系数恰好为 r 的设计矩阵（不含截距，已中心化）。"""
    Z = rng.normal(0, 1, (n, 2))
    Z -= Z.mean(0)
    # 先把两列变成样本上正交、方差为 1，再按 r 混合
    q, _ = np.linalg.qr(Z)
    q *= math.sqrt(n)
    x1 = q[:, 0]
    x2 = r * q[:, 0] + math.sqrt(1 - r * r) * q[:, 1]
    return np.column_stack([x1, x2])


def collinear_sim(r, n=100, reps=2000, lam=0.0, seed=0, beta=(1.0, 1.0), sigma=1.0):
    """固定 X（相关系数 r），重复抽误差：返回每次的系数估计（reps × 2）和 X。"""
    rng = np.random.default_rng(seed)
    X = correlated_design(n, r, rng)
    A = np.linalg.inv(X.T @ X + lam * np.eye(2)) @ X.T
    out = np.empty((reps, 2))
    for k in range(reps):
        y = X @ np.array(beta) + rng.normal(0, sigma, n)
        out[k] = A @ y
    return out, X


def vif(X):
    """每一列的方差膨胀因子 1/(1 − R_j²)：把第 j 列对其余列（加截距）回归。"""
    n, p = X.shape
    res = []
    for j in range(p):
        others = np.column_stack([np.ones(n), np.delete(X, j, axis=1)])
        coef = np.linalg.lstsq(others, X[:, j], rcond=None)[0]
        resid = X[:, j] - others @ coef
        sst = np.sum((X[:, j] - X[:, j].mean()) ** 2)
        res.append(sst / (resid @ resid))
    return np.array(res)


def fwl_coef(X, y, j):
    """Frisch–Waugh–Lovell：第 j 个系数 = y 对“x_j 去掉其他列以后的残差”的回归系数。"""
    Z = np.delete(X, j, axis=1)
    g = np.linalg.lstsq(Z, X[:, j], rcond=None)[0]
    xt = X[:, j] - Z @ g
    return (xt @ y) / (xt @ xt)


def het_sample(n, rng):
    """异方差的例子：y = 1 + x + ε，ε 的标准差 σ(x) = 0.3 + |x|（x 越远离 0 越吵）。"""
    x = rng.normal(0, 1, n)
    sd = 0.3 + np.abs(x)
    return x, 1.0 + x + sd * rng.normal(0, 1, n), sd


def wls(X, y, w):
    """加权最小二乘：最小化 Σ w_i (y_i − x_iᵀβ)²，等价于对 √w_i 缩放后的数据做 OLS。"""
    sw = np.sqrt(w)
    Xt, yt = X * sw[:, None], y * sw
    inv = np.linalg.inv(Xt.T @ Xt)
    b = inv @ Xt.T @ yt
    e = yt - Xt @ b
    s2 = e @ e / (len(y) - X.shape[1])
    return b, np.sqrt(np.diag(inv) * s2)


def het_remedies(n=200, reps=3000, seed=0):
    """比较：OLS + 经典标准误、OLS + 稳健标准误、WLS（知道真实方差）、FGLS（先用 log e² 对 |x| 回归估计方差）。
    返回每种方法斜率的平均、真实标准差、报告的标准误的平均、95% 区间的覆盖率。"""
    rng = np.random.default_rng(seed)
    t = 1.97
    acc = {k: [] for k in ["OLS，经典标准误", "OLS，稳健标准误", "WLS（已知方差）", "FGLS（估计方差）"]}
    for _ in range(reps):
        x, y, sd = het_sample(n, rng)
        X = np.column_stack([np.ones(n), x])
        b, se, ser = ols_fit(X, y)
        acc["OLS，经典标准误"].append((b[1], se[1]))
        acc["OLS，稳健标准误"].append((b[1], ser[1]))
        bw, sew = wls(X, y, 1 / sd ** 2)
        acc["WLS（已知方差）"].append((bw[1], sew[1]))
        e = y - X @ b
        Z = np.column_stack([np.ones(n), np.abs(x)])
        g = np.linalg.lstsq(Z, np.log(e ** 2 + 1e-12), rcond=None)[0]
        bf, sef = wls(X, y, 1 / np.exp(Z @ g))
        acc["FGLS（估计方差）"].append((bf[1], sef[1]))
    out = {}
    for k, v in acc.items():
        v = np.array(v)
        out[k] = {"mean": v[:, 0].mean(), "sd": v[:, 0].std(ddof=1), "se": v[:, 1].mean(),
                  "cover": np.mean(np.abs(v[:, 0] - 1) <= t * v[:, 1])}
    return out


def breusch_pagan(X, y, Z=None):
    """Breusch–Pagan（Koenker 版）：OLS 残差的平方对辅助变量 Z（含截距）回归，n·R² 近似服从自由度 Z 的列数 − 1 的卡方分布。
    Z 默认就是 X；把平方项也放进 Z 就是 White 检验的简化版。"""
    from scipy import stats
    Z = X if Z is None else Z
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e2 = (y - X @ b) ** 2
    g = np.linalg.lstsq(Z, e2, rcond=None)[0]
    r2 = 1 - np.sum((e2 - Z @ g) ** 2) / np.sum((e2 - e2.mean()) ** 2)
    stat = len(y) * r2
    return stat, stats.chi2.sf(stat, Z.shape[1] - 1)
