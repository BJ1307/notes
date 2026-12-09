"""第 9 题：交互项、显著性变化、假设检验、衰减偏差。手写 OLS（带完整的协方差矩阵），讲义里所有检验都用它。"""
import numpy as np
from scipy import stats


def ols(y, *cols, names=None):
    """y 对若干列（自动加截距）做 OLS。返回字典：系数、协方差矩阵（常规）、残差自由度、名字。"""
    X = np.column_stack([np.ones(len(y))] + [np.asarray(c, float) for c in cols])
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    df = len(y) - X.shape[1]
    s2 = e @ e / df                                                    # 残差方差的无偏估计
    return dict(beta=beta, cov=s2 * XtX_inv, df=df, names=["截距"] + (names or [f"x{i}" for i in range(1, len(cols) + 1)]))


def lincomb_test(fit, c):
    """检验线性组合 c'β = 0：估计值、标准误 √(c'Vc)、t、双侧 p。"""
    c = np.asarray(c, float)
    est = c @ fit["beta"]
    se = np.sqrt(c @ fit["cov"] @ c)
    t = est / se
    return dict(est=est, se=se, t=t, p=2 * stats.t.sf(abs(t), fit["df"]))


def joint_test(fit, Rm):
    """联合检验 Rβ = 0（R 有 q 行）：F = (Rβ)'(RVR')⁻¹(Rβ)/q，服从 F(q, 残差自由度)。"""
    Rm = np.atleast_2d(np.asarray(Rm, float))
    rb = Rm @ fit["beta"]
    F = rb @ np.linalg.solve(Rm @ fit["cov"] @ Rm.T, rb) / Rm.shape[0]
    return dict(F=F, p=stats.f.sf(F, Rm.shape[0], fit["df"]))


def coef_table(fit):
    se = np.sqrt(np.diag(fit["cov"]))
    t = fit["beta"] / se
    return [(n, b, s, tt, 2 * stats.t.sf(abs(tt), fit["df"])) for n, b, s, tt in zip(fit["names"], fit["beta"], se, t)]


# ---------------------------------------------------------------- 模拟数据
def interaction_data(n, rng, beta=(5, 2, 3, -0.5), noise=2.0):
    """Y = 5 + 2X + 3D − 0.5·X·D + 噪声；X 在 0 到 8 之间均匀，D 是 0/1 各一半。"""
    X = rng.uniform(0, 8, n)
    D = (rng.random(n) < 0.5).astype(float)
    Y = beta[0] + beta[1] * X + beta[2] * D + beta[3] * X * D + noise * rng.standard_normal(n)
    return X, D, Y


def two_signal_data(n, rng, kind):
    """两种"加入 X2 后 X2 不显著"的机制，以及一个"加入后才显著"的机制。
    proxy：Y 只依赖 X1，X2 只是 X1 的一个带噪声的影子 → X2 的系数本身变小。
    collinear：Y 同时依赖 X1、X2，但两者几乎一样 → 系数还在，标准误暴涨。
    suppressor：Y = 0.5·X1 − 0.6·X2 + 噪声，两者高度正相关，系数选得让 Cov(Y, X1) ≈ 0
                → 单独看 X1 几乎没关系，放在一起两个都显著。"""
    if kind == "proxy":
        X1 = rng.standard_normal(n); X2 = X1 + 0.6 * rng.standard_normal(n)
        Y = 0.3 * X1 + rng.standard_normal(n)
    elif kind == "collinear":
        Z = rng.standard_normal(n); X1 = Z + 0.08 * rng.standard_normal(n); X2 = Z + 0.08 * rng.standard_normal(n)
        Y = 0.15 * X1 + 0.15 * X2 + rng.standard_normal(n)
    elif kind == "suppressor":
        Z = rng.standard_normal(n); X1 = Z + 0.45 * rng.standard_normal(n); X2 = Z + 0.45 * rng.standard_normal(n)
        Y = 0.5 * X1 - 0.6 * X2 + rng.standard_normal(n)
    else:
        raise ValueError(kind)
    return X1, X2, Y


def measurement_error_data(n, rng, var_x=3.0, var_u=1.0, var_e=1.0, var_v=0.0, slope=2.0, k=1):
    """真实模型 Y* = 1 + 2·X* + ε。观测到的 X = X* + u（k 次独立测量取平均时噪声方差变成 var_u/k），观测到的 Y = Y* + v。"""
    Xs = np.sqrt(var_x) * rng.standard_normal(n)
    u = np.sqrt(var_u) * rng.standard_normal((k, n)).mean(axis=0)
    Y = 1 + slope * Xs + np.sqrt(var_e) * rng.standard_normal(n) + np.sqrt(var_v) * rng.standard_normal(n)
    return Xs, Xs + u, Y
