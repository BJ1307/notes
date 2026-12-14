"""拓展：岭回归的留一法交叉验证有闭式解 e_i / (1 − H_ii)。"""
import numpy as np


def loo_closed(X, y, lam):
    """不带截距。H = X (XᵀX + λI)⁻¹ Xᵀ，留一法残差 = 普通残差 / (1 − H_ii)。"""
    A = X.T @ X + lam * np.eye(X.shape[1])
    H = X @ np.linalg.solve(A, X.T)
    e = y - H @ y
    return e / (1 - np.diag(H))


def loo_brute(X, y, lam):
    """真的去掉第 i 个点重拟合 n 次。"""
    out = []
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        b = np.linalg.solve(X[m].T @ X[m] + lam * np.eye(X.shape[1]), X[m].T @ y[m])
        out.append(y[i] - X[i] @ b)
    return np.array(out)
