"""第 35 题：岭回归系数相对 OLS 系数的变化 (ridge − OLS) / OLS。

单变量（带截距，截距不惩罚，等价于先把 x、y 中心化）：
    目标函数 "mse"：(1/n) Σ (y − βx)^2 + λ β^2   →  β_R / β_O = v / (v + λ)，v = (1/n) Σ (x − x̄)^2
    目标函数 "rss"：     Σ (y − βx)^2 + λ β^2   →  β_R / β_O = n v / (n v + λ)
所以相对变化 = −λ / (v + λ)（mse 约定），只和 Var(x)、λ 有关，在 (−1, 0] 里。

多变量：β_R = (C + λI)^{-1} C β_O，C = X^T X / n。单个坐标的相对变化可以是正的，也可以小于 −1。
"""
import numpy as np


# ---------------------------------------------------------------------------
# 单变量
# ---------------------------------------------------------------------------
def make_xy(n, sx, sy, rho, seed, mx=0.0, my=0.0):
    """造一组数据：x 的标准差约 sx，y 的标准差约 sy，x、y 的相关系数约 rho。"""
    rng = np.random.default_rng(seed)
    z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
    x = mx + sx * z1
    y = my + sy * (rho * z1 + np.sqrt(1 - rho ** 2) * z2)
    return x, y


def moments(x, y):
    """中心化以后的 v = Var(x)（除以 n）、c = Cov(x, y)、n。"""
    xc, yc = x - x.mean(), y - y.mean()
    n = len(x)
    return (xc @ xc) / n, (xc @ yc) / n, n


def ols_ridge_1d(x, y, lam, convention="mse"):
    """返回 (β_OLS, β_ridge)。截距不惩罚：先中心化，截距 = ȳ − β x̄。"""
    v, c, n = moments(x, y)
    b_ols = c / v
    if convention == "mse":      # (1/n) RSS + λ β^2
        b_r = c / (v + lam)
    elif convention == "rss":    # RSS + λ β^2
        b_r = (n * c) / (n * v + lam)
    elif convention == "half":   # (1/2n) RSS + (λ/2) β^2（glmnet 的写法），和 mse 一样
        b_r = c / (v + lam)
    else:
        raise ValueError(convention)
    return b_ols, b_r


def relative_change(x, y, lam, convention="mse"):
    b_o, b_r = ols_ridge_1d(x, y, lam, convention)
    return (b_r - b_o) / b_o


def rel_formula(v, lam):
    """mse 约定下的公式：−λ / (v + λ)。"""
    return -lam / (v + lam)


def ridge_by_minimizing(x, y, lam, grid=None):
    """不用公式：在一条很细的 β 网格上直接找让 (1/n)RSS + λβ² 最小的 β（截距取最优值），用来核对公式。"""
    xc, yc = x - x.mean(), y - y.mean()
    b_o = (xc @ yc) / (xc @ xc)
    grid = np.linspace(-3 * abs(b_o) - 1, 3 * abs(b_o) + 1, 200001) if grid is None else grid
    obj = np.array([np.mean((yc - b * xc) ** 2) + lam * b * b for b in grid[::50]])
    i = int(np.argmin(obj)) * 50
    lo, hi = max(i - 60, 0), min(i + 60, len(grid) - 1)
    fine = grid[lo:hi + 1]
    obj = np.array([np.mean((yc - b * xc) ** 2) + lam * b * b for b in fine])
    return fine[int(np.argmin(obj))]


# ---------------------------------------------------------------------------
# 多变量
# ---------------------------------------------------------------------------
def ridge_from_C(C, b_ols, lam):
    """β_R = (C + λI)^{-1} C β_O（mse 约定，C = X^T X / n，数据已中心化）。"""
    C = np.asarray(C, float)
    return np.linalg.solve(C + lam * np.eye(len(C)), C @ np.asarray(b_ols, float))


def ridge_multi(X, y, lam):
    """直接从数据算：中心化后 β_R = (X^T X / n + λ I)^{-1} X^T y / n。"""
    Xc, yc = X - X.mean(0), y - y.mean()
    n, p = Xc.shape
    return np.linalg.solve(Xc.T @ Xc / n + lam * np.eye(p), Xc.T @ yc / n)


def ols_multi(X, y):
    Xc, yc = X - X.mean(0), y - y.mean()
    return np.linalg.lstsq(Xc, yc, rcond=None)[0]


def pc_shrinkage(C, lam):
    """C 的特征值 d 和每个主成分方向上的保留比例 d / (d + λ)。"""
    d, V = np.linalg.eigh(np.asarray(C, float))
    return d, V, d / (d + lam)


def norm_ratio_bounds(C, lam):
    """||β_R|| / ||β_O|| 一定落在 [d_min/(d_min+λ), d_max/(d_max+λ)] 里。"""
    d = np.linalg.eigvalsh(np.asarray(C, float))
    return d.min() / (d.min() + lam), d.max() / (d.max() + lam)
