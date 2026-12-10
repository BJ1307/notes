"""第 36 题：岭回归的惩罚形式和约束形式。

惩罚形式：  min_β ||y − Xβ||² + λ ||β||²                 （λ ≥ 0）
约束形式：  min_β ||y − Xβ||²   使得 ||β||² ≤ t           （t ≥ 0）
数据先中心化（截距不惩罚、不受约束）。下面全部用"平方误差之和"的写法。

- ridge(X, y, lam)          ：惩罚形式的解，用 SVD：β = V diag(d/(d²+λ)) Uᵀy
- norm2_of_lambda           ：t(λ) = ||β_λ||² = Σ (d_j c_j / (d_j² + λ))²，c = Uᵀy
- lambda_for_t              ：给定 t，二分找 λ，使 ||β_λ||² = t
- constrained_pgd           ：不用任何公式，直接解约束形式（投影梯度下降：走一步梯度，再缩回球里）
- kkt_lambda                ：从约束形式的解反推 λ：Xᵀ(y − Xβ) = λβ
"""
import numpy as np


def center(X, y):
    X = np.asarray(X, float); y = np.asarray(y, float)
    return X - X.mean(0), y - y.mean()


def svd_parts(X, y):
    """中心化后做 SVD：Xc = U diag(d) Vᵀ；c = Uᵀ yc 是 y 在每个主方向上的坐标。"""
    Xc, yc = center(X, y)
    U, d, Vt = np.linalg.svd(Xc, full_matrices=False)
    return U, d, Vt, U.T @ yc


def ridge(X, y, lam):
    """惩罚形式的解。λ = 0 时给出最小范数的 OLS 解（OLS 不唯一时也成立）。"""
    U, d, Vt, c = svd_parts(X, y)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(d > 1e-12, d / (d ** 2 + lam), 0.0)
    return Vt.T @ (f * c)


def rss(X, y, beta):
    Xc, yc = center(X, y)
    r = yc - Xc @ beta
    return float(r @ r)


def norm2_of_lambda(X, y, lam):
    U, d, Vt, c = svd_parts(X, y)
    keep = d > 1e-12
    return float(np.sum((d[keep] * c[keep] / (d[keep] ** 2 + lam)) ** 2))


def t_max(X, y):
    """约束起作用的上限：最小范数 OLS 解的范数平方。t 大于等于它时约束不起作用，λ = 0。"""
    return norm2_of_lambda(X, y, 0.0)


def lambda_for_t(X, y, t, tol=1e-13):
    """给定 0 < t < t_max，找 λ > 0 使 ||β_λ||² = t。t(λ) 严格递减，所以在 log λ 上二分。"""
    if t >= t_max(X, y):
        return 0.0
    if t <= 0:
        return np.inf
    lo, hi = 1e-12, 1.0
    while norm2_of_lambda(X, y, hi) > t:
        hi *= 2
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if norm2_of_lambda(X, y, mid) > t:
            lo = mid
        else:
            hi = mid
        if hi / lo - 1 < tol:
            break
    return np.sqrt(lo * hi)


def project_ball(beta, t):
    """投影到球 {||β||² ≤ t}：在球里就不动，在球外就沿着原点方向缩到球面上。"""
    n2 = beta @ beta
    return beta if n2 <= t else beta * np.sqrt(t / n2)


def constrained_pgd(X, y, t, iters=20000, beta0=None, history=False):
    """投影梯度下降解约束形式。步长 1/L，L = 2 d_max² 是梯度的 Lipschitz 常数。"""
    Xc, yc = center(X, y)
    L = 2 * np.linalg.norm(Xc, 2) ** 2
    beta = np.zeros(Xc.shape[1]) if beta0 is None else np.asarray(beta0, float)
    hist = [beta.copy()]
    for _ in range(iters):
        grad = -2 * Xc.T @ (yc - Xc @ beta)
        beta = project_ball(beta - grad / L, t)
        if history:
            hist.append(beta.copy())
    return (beta, np.array(hist)) if history else beta


def kkt_lambda(X, y, beta):
    """约束起作用时，KKT 条件 Xᵀ(y − Xβ) = λβ。两边和 β 做内积：λ = βᵀXᵀ(y − Xβ) / ||β||²。"""
    Xc, yc = center(X, y)
    g = Xc.T @ (yc - Xc @ beta)
    return float(beta @ g / (beta @ beta))


def make_data(n=60, seed=0, corr=0.6, beta=(2.0, -1.0), noise=1.0):
    """两个相关的自变量。"""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 2))
    X = np.column_stack([z[:, 0], corr * z[:, 0] + np.sqrt(1 - corr ** 2) * z[:, 1]])
    y = X @ np.asarray(beta) + noise * rng.standard_normal(n)
    return X, y
