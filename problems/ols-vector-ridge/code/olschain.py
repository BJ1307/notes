"""OLS 的向量写法、闭式解、最大似然、共线性和岭回归。只用来核对页面里的手算。"""
from fractions import Fraction as F
import numpy as np

X_EX = np.array([[1, 0], [1, 1], [1, 2], [1, 3]], dtype=float)   # 截距列 + x
Y_EX = np.array([1, 3, 2, 5], dtype=float)


def ols(X, y):
    """正规方程 X'X β = X'y 的解（要求 X 列满秩）。"""
    return np.linalg.solve(X.T @ X, X.T @ y)


def ols_exact():
    """0.1 的例子用分数精确算：β = (X'X)^{-1} X'y。"""
    xtx = [[F(4), F(6)], [F(6), F(14)]]
    xty = [F(11), F(22)]
    det = xtx[0][0] * xtx[1][1] - xtx[0][1] * xtx[1][0]
    inv = [[xtx[1][1] / det, -xtx[0][1] / det], [-xtx[1][0] / det, xtx[0][0] / det]]
    return [inv[0][0] * xty[0] + inv[0][1] * xty[1], inv[1][0] * xty[0] + inv[1][1] * xty[1]]


def rss(X, y, b):
    r = y - X @ b
    return float(r @ r)


def gaussian_loglik(X, y, b, s2):
    n = len(y)
    return -n / 2 * np.log(2 * np.pi * s2) - rss(X, y, b) / (2 * s2)


def mle(X, y):
    """正态误差下的最大似然：β 同 OLS，σ² = RSS/n（不是 RSS/(n − p)）。"""
    b = ols(X, y)
    return b, rss(X, y, b) / len(y)


def collinear_design():
    """在例子里加一列 2x：X 的三列线性相关，X'X 奇异。"""
    x = X_EX[:, 1]
    return np.column_stack([np.ones(4), x, 2 * x])


def min_norm(X, y):
    """伪逆给出的最小范数解。"""
    return np.linalg.pinv(X) @ y


def ridge(X, y, lam, penalize_intercept=False):
    """岭回归闭式解 (X'X + λD)^{-1} X'y；D 是单位阵，默认不惩罚第一列（截距）。"""
    D = np.eye(X.shape[1])
    if not penalize_intercept:
        D[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + lam * D, X.T @ y)


def ridge_centered_t(lam):
    """中心化后只看斜率两列 (x_c, 2x_c)：岭解是 t (1, 2)，t = x'y / (5 x'x + λ)。"""
    return 5.5 / (25 + lam)
