"""XᵀX 的秩、最小二乘、岭回归和 Lasso、条件数：本页的数值例子。"""
import numpy as np


def wide_example(m=3, n=5, seed=0):
    """m < n 的随机矩阵：XᵀX 的秩、特征值、一个零空间向量。"""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((m, n))
    G = X.T @ X
    ev = np.linalg.eigvalsh(G)
    _, s, Vt = np.linalg.svd(X)
    v = Vt[-1]                                     # X v = 0 的一个单位向量
    return X, G, ev, np.linalg.matrix_rank(G), v, s


def singular_checks(A):
    """奇异方阵的几个等价性质，逐一算出来。"""
    n = A.shape[0]
    s = np.linalg.svd(A, compute_uv=False)
    tol = s.max() * n * np.finfo(float).eps
    return dict(det=np.linalg.det(A), rank=np.linalg.matrix_rank(A), min_abs_eig=np.abs(np.linalg.eigvals(A)).min(),
                min_sv=s.min(), cond=s.max() / s.min() if s.min() > tol else np.inf)


def ols_gradient(X, y, b):
    return -2 * X.T @ (y - X @ b)


def pythagoras_gap(X, y, b):
    """f(b) - f(b̂) - ||X(b - b̂)||²，应当是 0。"""
    bh = np.linalg.lstsq(X, y, rcond=None)[0]
    f = lambda c: float(np.sum((y - X @ c) ** 2))
    return f(b) - f(bh) - float(np.sum((X @ (b - bh)) ** 2))


def soft(z, t):
    return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)


def lasso_cd(X, y, alpha, iters=100000, tol=1e-13):
    """坐标下降，目标 (1/2m)||y - Xb||² + alpha ||b||₁（不含截距，和 sklearn fit_intercept=False 一致）。"""
    m, n = X.shape
    b = np.zeros(n)
    r = y.astype(float).copy()                     # 残差 y - Xb
    col2 = (X ** 2).sum(axis=0) / m
    for it in range(iters):
        delta = 0.0
        for j in range(n):
            old = b[j]
            rho = X[:, j] @ r / m + col2[j] * old  # 去掉第 j 个特征后的残差和 x_j 的内积
            b[j] = soft(rho, alpha) / col2[j]
            if b[j] != old:
                r -= X[:, j] * (b[j] - old)
                delta = max(delta, abs(b[j] - old))
        if delta < tol:
            return b, it + 1
    return b, iters


def lasso_ista(X, y, alpha, iters=5000):
    """近端梯度（ISTA）：先沿负梯度走一步，再软阈值。"""
    m, n = X.shape
    L = np.linalg.norm(X, 2) ** 2 / m              # 梯度的 Lipschitz 常数
    b = np.zeros(n)
    for _ in range(iters):
        b = soft(b + X.T @ (y - X @ b) / (m * L), alpha / L)
    return b


def ridge(X, y, lam):
    n = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(n), X.T @ y)


def ridge_svd(X, y, lam):
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    return Vt.T @ (s / (s ** 2 + lam) * (U.T @ y))


def collinear_design(m=50, eps=1e-3, seed=0):
    """两列几乎一样：x2 = x1 + eps * 噪声。"""
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(m)
    x2 = x1 + eps * rng.standard_normal(m)
    return np.c_[x1, x2]


def solve_errors(eps_list, m=50, seeds=range(30)):
    """y = X β 精确成立（没有噪声），比较三种解法的相对误差（30 个随机设计和随机 β 的中位数）：误差只来自浮点运算。"""
    rows = []
    for eps in eps_list:
        out = []
        for seed in seeds:
            rng = np.random.default_rng(1000 + seed)
            X = collinear_design(m, eps, seed)
            beta = rng.standard_normal(2)
            y = X @ beta
            try:
                b_ne = np.linalg.solve(X.T @ X, X.T @ y)
            except np.linalg.LinAlgError:       # 浮点意义下已经奇异，正规方程解不出来
                b_ne = np.full(2, np.nan)
            Q, R = np.linalg.qr(X)
            b_qr = np.linalg.solve(R, Q.T @ y)
            b_sv = np.linalg.lstsq(X, y, rcond=None)[0]
            err = lambda b: np.linalg.norm(b - beta) / np.linalg.norm(beta)
            out.append((np.linalg.cond(X), np.linalg.cond(X.T @ X), err(b_ne), err(b_qr), err(b_sv)))
        out = np.array(out)
        fails = int(np.isnan(out[:, 2]).sum())
        out[np.isnan(out[:, 2]), 2] = np.inf
        rows.append((eps, *np.median(out, axis=0), fails))
    return rows


def noisy_fit_variability(eps=1e-3, m=50, sd=0.1, R=200, seed=0):
    """统计上的不稳定：同一个设计、重复加噪声，OLS 和岭回归系数的散布。"""
    rng = np.random.default_rng(seed)
    X = collinear_design(m, eps, seed)
    beta = np.array([1.0, 1.0])
    ols, rid = [], []
    for _ in range(R):
        y = X @ beta + sd * rng.standard_normal(m)
        ols.append(np.linalg.lstsq(X, y, rcond=None)[0])
        rid.append(ridge(X, y, 1.0))
    return X, np.array(ols), np.array(rid)
