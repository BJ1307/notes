"""把 Lasso 写成二次规划：拆成正负两部分（u, v ≥ 0），或者加辅助变量 t ≥ |β|。用带边界约束的拟牛顿法（L-BFGS-B）求解，和坐标下降比较。"""
import numpy as np
from scipy.optimize import minimize


def qp_matrices(X, y, alpha):
    """目标 (1/2m)||y − X(u − v)||² + α 1ᵀ(u + v)，写成 ½ zᵀ Q z + cᵀ z + 常数，z = (u, v) ≥ 0。"""
    m, n = X.shape
    G = X.T @ X / m
    g = X.T @ y / m
    Q = np.block([[G, -G], [-G, G]])
    c = np.concatenate([alpha - g, alpha + g])
    return Q, c


def lasso_split_qp(X, y, alpha):
    """解 min ½ zᵀQz + cᵀz，z ≥ 0（只有边界约束，用 L-BFGS-B）。返回 β = u − v 以及 u、v。"""
    Q, c = qp_matrices(X, y, alpha)
    n = X.shape[1]
    f = lambda z: 0.5 * z @ Q @ z + c @ z
    grad = lambda z: Q @ z + c
    res = minimize(f, np.zeros(2 * n), jac=grad, method="L-BFGS-B", bounds=[(0, None)] * (2 * n),
                   options={"ftol": 1e-16, "gtol": 1e-12, "maxiter": 20000})
    u, v = res.x[:n], res.x[n:]
    return u - v, u, v


def objective(X, y, b, alpha):
    m = len(y)
    r = y - X @ b
    return r @ r / (2 * m) + alpha * np.abs(b).sum()


def kkt_gap(X, y, b, alpha, tol=1e-6):
    """KKT：非零系数处 x_jᵀ(y − Xb)/m = α·sign(b_j)；零系数处绝对值 ≤ α。返回最大违反量。"""
    m = len(y)
    g = X.T @ (y - X @ b) / m
    nz = np.abs(b) > tol
    v1 = np.abs(g[nz] - alpha * np.sign(b[nz])).max(initial=0.0)
    v2 = np.maximum(np.abs(g[~nz]) - alpha, 0).max(initial=0.0)
    return max(v1, v2)


def both_positive_improvement(u, v, X, y, alpha):
    """如果某个 j 上 u_j、v_j 都大于 0，同时减去 min(u_j, v_j)：β 不变，目标减少 2α·min。"""
    d = np.minimum(u, v)
    b = u - v
    before = objective(X, y, b, 0) + alpha * (u + v).sum()
    after = objective(X, y, b, 0) + alpha * (u - d + v - d).sum()
    return before - after, 2 * alpha * d.sum()
