"""第 27 题：只有一个普通最小二乘（OLS）求解器，怎么做岭回归。

岭回归：min_β ‖y − Xβ‖² + λ‖β‖²，解 β = (XᵀX + λI)⁻¹Xᵀy。
做法：在 X 下面加 p 行 √λ·I，在 y 下面加 p 个 0，对新的数据做 OLS。
因为 ‖[y; 0] − [X; √λI]β‖² = ‖y − Xβ‖² + ‖0 − √λβ‖² = ‖y − Xβ‖² + λ‖β‖²，两个问题的目标函数完全相同。
"""
import numpy as np


def ols(X, y):
    """"现成的 OLS 求解器"：numpy 的 lstsq（内部用 SVD），解 min ‖y − Xβ‖²。"""
    return np.linalg.lstsq(X, y, rcond=None)[0]


def ridge_closed(X, y, lam):
    """教科书公式：解线性方程组 (XᵀX + λI)β = Xᵀy（不含截距）。"""
    p = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(p), X.T @ y)


def augment(X, y, lam, prior=None, weights=None):
    """构造增广数据。

    X̃ = [X; √λ·D]，ỹ = [y; √λ·D·β₀]，D = diag(√weights)。
    weights：每个系数各自的惩罚倍数（默认全是 1；某个为 0 表示这个系数不惩罚）。
    prior：往哪里收缩（默认往 0）。惩罚变成 λ·Σ_j weights_j·(β_j − β₀_j)²。
    """
    n, p = X.shape
    w = np.ones(p) if weights is None else np.asarray(weights, float)
    b0 = np.zeros(p) if prior is None else np.asarray(prior, float)
    D = np.diag(np.sqrt(w))                       # 对角线是 √weights_j
    X_aug = np.vstack([X, np.sqrt(lam) * D])      # 在 X 下面拼上 p 行"假数据"
    y_aug = np.concatenate([y, np.sqrt(lam) * D @ b0])  # 假数据的"观测值"：√λ·√w_j·β₀_j（默认 0）
    return X_aug, y_aug


def ridge_via_ols(X, y, lam, fit_intercept=True, **kw):
    """用增广数据 + OLS 求岭回归。fit_intercept=True 时截距不受惩罚：
    在 X 前面加一列 1，增广的那几行在这一列上填 0（weights 里对应 0），截距就没有"假数据"把它拉向 0。"""
    if not fit_intercept:
        Xa, ya = augment(X, y, lam, **kw)
        return 0.0, ols(Xa, ya)
    n, p = X.shape
    X1 = np.column_stack([np.ones(n), X])         # 第 0 列是截距
    w = np.concatenate([[0.0], np.ones(p) if kw.get("weights") is None else kw["weights"]])
    prior = None if kw.get("prior") is None else np.concatenate([[0.0], kw["prior"]])
    Xa, ya = augment(X1, y, lam, prior=prior, weights=w)
    b = ols(Xa, ya)
    return b[0], b[1:]


def ridge_centered(X, y, lam):
    """截距的另一种做法：先把 X 和 y 都减去均值，做不带截距的岭回归，再补回截距 ȳ − x̄ᵀβ。"""
    xm, ym = X.mean(0), y.mean()
    b = ridge_closed(X - xm, y - ym, lam)
    return ym - xm @ b, b


def ridge_svd(X, y, lam):
    """SVD 写法：X = U·diag(d)·Vᵀ，β = V·diag(d/(d² + λ))·Uᵀy。
    同时返回有效自由度 df = Σ d²/(d² + λ)：λ = 0 时等于 p，λ → ∞ 时趋于 0。"""
    U, d, Vt = np.linalg.svd(X, full_matrices=False)
    shrink = d / (d ** 2 + lam)
    return Vt.T @ (shrink * (U.T @ y)), float(np.sum(d ** 2 / (d ** 2 + lam)))


def objective(X, y, beta, lam, intercept=0.0):
    """岭回归的目标函数 ‖y − b₀ − Xβ‖² + λ‖β‖²。"""
    r = y - intercept - X @ beta
    return float(r @ r + lam * beta @ beta)


def cond_numbers(X, lam):
    """条件数（最大奇异值 / 最小奇异值）：越大，数值误差被放大得越厉害。
    返回 (X 的, XᵀX + λI 的, 增广矩阵的)。正规方程的条件数是增广矩阵的平方。"""
    Xa, _ = augment(X, np.zeros(len(X)), lam)
    return np.linalg.cond(X), np.linalg.cond(X.T @ X + lam * np.eye(X.shape[1])), np.linalg.cond(Xa)


def make_collinear(n=60, p=3, rho=0.98, noise=1.0, beta=(1.0, 1.0, 0.0), seed=0):
    """造一组高度相关的特征：每一列 = 共同部分 + 一点点自己的部分，两两相关系数约为 rho。"""
    rng = np.random.default_rng(seed)
    common = rng.standard_normal((n, 1))
    X = np.sqrt(rho) * common + np.sqrt(1 - rho) * rng.standard_normal((n, p))
    y = X @ np.asarray(beta[:p], float) + noise * rng.standard_normal(n)
    return X, y
