"""第 40 题：只用 X1 回归时 X1 的系数为正，加入 X2 后变成负的。

遗漏变量公式（样本内恒等式，不需要任何分布假设）：
    b1_short = b1_long + b2_long · δ，δ = X2 对 X1 回归的斜率 = Cov(X1, X2) / Var(X1)。
用相关系数写（都标准化以后）：
    b1_short ∝ r_y1，  b1_long ∝ (r_y1 − r_y2 · r_12) / (1 − r_12²)。
所以变号 ⟺ r_y1 和 r_y1 − r_y2·r_12 符号相反。
"""
import numpy as np


def ols(X, y):
    """带截距的 OLS，返回系数（不含截距）。"""
    X = np.asarray(X, float).reshape(len(y), -1)
    A = np.column_stack([np.ones(len(y)), X])
    return np.linalg.lstsq(A, y, rcond=None)[0][1:]


def short_long(x1, x2, y):
    b_short = ols(x1, y)[0]
    b1_long, b2_long = ols(np.column_stack([x1, x2]), y)
    delta = ols(x1, x2)[0]
    return dict(b_short=b_short, b1_long=b1_long, b2_long=b2_long, delta=delta,
                ovb=b2_long * delta, identity_gap=b_short - (b1_long + b2_long * delta))


def corr_matrix(x1, x2, y):
    C = np.corrcoef(np.vstack([x1, x2, y]))
    return C[0, 1], C[0, 2], C[1, 2]          # r12, ry1, ry2


def flips_from_corr(r12, ry1, ry2):
    """由三个相关系数判断是否变号（标准化后的短回归系数 = ry1，长回归系数 = (ry1 − ry2 r12)/(1 − r12²)）。"""
    b_short = ry1
    b_long = (ry1 - ry2 * r12) / (1 - r12 ** 2)
    return b_short, b_long, b_short * b_long < 0


def valid_corr(r12, ry1, ry2):
    """三个相关系数能不能同时出现：相关矩阵要半正定，等价于 1 − r12² − ry1² − ry2² + 2 r12 ry1 ry2 ≥ 0。"""
    return 1 - r12 ** 2 - ry1 ** 2 - ry2 ** 2 + 2 * r12 * ry1 * ry2 >= 0


def make_flip_data(n=200, seed=0, rho=0.8, b1=-1.0, b2=2.0, noise=1.0):
    """X1、X2 强正相关；真实模型 y = b1·X1 + b2·X2 + 噪声，b1 < 0 < b2。只用 X1 时，X1 替 X2 "背锅"，系数变正。"""
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n)
    x2 = rho * x1 + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
    y = b1 * x1 + b2 * x2 + noise * rng.standard_normal(n)
    return x1, x2, y


def simpson_groups(seed=0, n_per=60):
    """辛普森悖论：X2 是组别（0/1）。组内 X1 越大 y 越小，但 X1 大的组整体 y 高。"""
    rng = np.random.default_rng(seed)
    xs, gs, ys = [], [], []
    for g, (mx, my) in enumerate([(0.0, 0.0), (4.0, 6.0)]):
        x = mx + rng.standard_normal(n_per)
        y = my - 0.8 * (x - mx) + 0.6 * rng.standard_normal(n_per)
        xs.append(x); ys.append(y); gs.append(np.full(n_per, float(g)))
    return np.concatenate(xs), np.concatenate(gs), np.concatenate(ys)
