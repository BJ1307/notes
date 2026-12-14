"""第 339 题（citsec onsite，QR 二面）：从 100 个特征里选 1 个；两个特征一起时的相关；
多重共线性下什么扰动让预测剧变；一百万个特征时闭式解还能不能用。数据都是模拟的。"""
import numpy as np


def hourly_panel(n=17_640, p=100, seed=0):
    """模拟“10 年小时数据”：n ≈ 252 天 × 7 小时 × 10 年。100 个标准化特征，彼此有一点相关；
    y 只和其中几个特征有很弱的线性关系（日内收益的典型信噪比）。"""
    rng = np.random.default_rng(seed)
    f = rng.standard_normal((n, 5))                         # 5 个公共因子让特征之间相关
    L = rng.normal(0, 0.4, (5, p))
    X = f @ L + rng.standard_normal((n, p))
    X = (X - X.mean(0)) / X.std(0)
    beta = np.zeros(p); beta[[3, 17, 42]] = [0.04, -0.03, 0.025]
    y = X @ beta + rng.standard_normal(n)
    return X, (y - y.mean()) / y.std()


def single_stats(X, y):
    """每个特征单独回归：斜率、相关系数、t 值。"""
    n = len(y)
    xc = X - X.mean(0); yc = y - y.mean()
    sxx = (xc**2).sum(0); sxy = xc.T @ yc; syy = yc @ yc
    slope = sxy / sxx
    r = sxy / np.sqrt(sxx * syy)
    t = r * np.sqrt((n - 2) / (1 - r**2))
    return slope, r, t


def multiple_r2(r1, r2, r12):
    """y 对 x1、x2 一起回归的 R²（只用三个相关系数）。"""
    return (r1**2 + r2**2 - 2 * r1 * r2 * r12) / (1 - r12**2)


def r12_range(r1, r2):
    """让 3×3 相关矩阵半正定的 corr(x1, x2) 的范围（和第 340 题同一个公式）。"""
    s = np.sqrt((1 - r1**2) * (1 - r2**2))
    return r1 * r2 - s, r1 * r2 + s


def collinear_demo(n=500, rho=0.999, sigma=1.0, seed=1, shrink=0.5):
    """两个几乎相同的特征。返回 SVD、两种新数据点的预测标准差；
    以及把训练数据沿最小奇异方向扰动（最小奇异值乘以 shrink）之后，β̂、样本内 ŷ、样本外预测各变了多少。"""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    X = np.column_stack([z, rho * z + np.sqrt(1 - rho**2) * rng.standard_normal(n)])
    y = X @ np.array([1.0, 1.0]) + sigma * rng.standard_normal(n)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    G = np.linalg.inv(X.T @ X)
    along, perp = np.array([1, 1]) / np.sqrt(2), np.array([1, -1]) / np.sqrt(2)
    pred_sd = {"沿着共线方向 (1, 1)/√2": sigma * np.sqrt(along @ G @ along),
               "垂直于共线方向 (1, −1)/√2": sigma * np.sqrt(perp @ G @ perp)}
    dX = -(1 - shrink) * s[-1] * np.outer(U[:, -1], Vt[-1])     # 只改最小奇异值：s_min → shrink × s_min
    Xp = X + dX
    beta_p = np.linalg.solve(Xp.T @ Xp, Xp.T @ y)
    return dict(X=X, y=y, s=s, Vt=Vt, beta=beta, beta_p=beta_p, pred_sd=pred_sd,
                rel_dX=np.linalg.norm(dX) / np.linalg.norm(X),
                rel_dyhat=np.linalg.norm(Xp @ beta_p - X @ beta) / np.linalg.norm(X @ beta),
                perp_pred=(perp @ beta, perp @ beta_p))


def ridge_dual(X, y, lam):
    """对偶形式：β = Xᵀ(XXᵀ + λI)⁻¹ y，只解 n × n 的方程组（d ≫ n 时便宜）。"""
    n = X.shape[0]
    return X.T @ np.linalg.solve(X @ X.T + lam * np.eye(n), y)


def ridge_cg(X, y, lam, tol=1e-10, maxit=500):
    """共轭梯度解 (XᵀX + λI)β = Xᵀy：从不形成 XᵀX，每步只做两次矩阵乘向量（O(nd)）。"""
    b = X.T @ y
    beta = np.zeros(X.shape[1]); r = b.copy(); p = r.copy(); rs = r @ r
    for it in range(maxit):
        Ap = X.T @ (X @ p) + lam * p
        a = rs / (p @ Ap)
        beta += a * p; r -= a * Ap
        rs_new = r @ r
        if np.sqrt(rs_new) < tol * np.sqrt(b @ b):
            return beta, it + 1
        p = r + rs_new / rs * p; rs = rs_new
    return beta, maxit


def memory_cost(d, n=17_640):
    """d 个特征时，各种做法的内存（GB，float64）和运算量（次浮点运算）的量级。"""
    return dict(XtX_GB=d * d * 8 / 1e9, X_GB=n * d * 8 / 1e9, form_XtX_flops=n * d * d, invert_flops=d**3,
                dual_GB=n * n * 8 / 1e9, dual_flops=n * n * d, matvec_flops=2 * n * d)
