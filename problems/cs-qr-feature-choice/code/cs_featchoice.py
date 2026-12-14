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


def r2_score(y, yhat):
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def time_split(X, y, frac=0.8):
    """按时间切分：前 80% 训练、后 20% 测试。比较“100 个特征一起的 OLS”和“训练集上 |t| 最大的单个特征”。"""
    k = int(len(y) * frac)
    Xtr, ytr, Xte, yte = X[:k], y[:k], X[k:], y[k:]
    b = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
    _, rtr, ttr = single_stats(Xtr, ytr)
    j = int(np.argmax(np.abs(ttr)))
    bj = (Xtr[:, j] @ ytr) / (Xtr[:, j] @ Xtr[:, j])
    return dict(k=k, all_in=r2_score(ytr, Xtr @ b), all_out=r2_score(yte, Xte @ b),
                j=j, t_tr=float(ttr[j]), one_in=r2_score(ytr, Xtr[:, j] * bj), one_out=r2_score(yte, Xte[:, j] * bj))


def null_max_t(p=100, trials=20_000, seed=0):
    """100 个都没用的特征：t 值近似独立标准正态。返回最大 |t| 的平均和超过 2 的比例。"""
    m = np.abs(np.random.default_rng(seed).standard_normal((trials, p))).max(1)
    return float(m.mean()), float((m > 2).mean())


def corr_data_check(r1, r2, r12, n=1_000_000, seed=4):
    """按给定的三个相关系数生成 (y, x1, x2)，真的做一次回归，返回 corr(y, ŷ)。"""
    C = np.array([[1, r1, r2], [r1, 1, r12], [r2, r12, 1]])
    Z = np.random.default_rng(seed).standard_normal((n, 3)) @ np.linalg.cholesky(C).T
    y, Xs = Z[:, 0], Z[:, 1:]
    b = np.linalg.lstsq(Xs, y, rcond=None)[0]
    return float(np.corrcoef(y, Xs @ b)[0, 1])


def mc_pred_sd(trials=4000, seed=7, **kw):
    """固定 X，重抽噪声 trials 次，每次重新拟合，看两个新数据点上预测的标准差。"""
    D = collinear_demo(**kw)
    X = D["X"]; rng = np.random.default_rng(seed)
    along, perp = np.array([1, 1]) / np.sqrt(2), np.array([1, -1]) / np.sqrt(2)
    B = np.array([np.linalg.solve(X.T @ X, X.T @ (X @ np.ones(2) + rng.standard_normal(len(X)))) for _ in range(trials)])
    return float((B @ along).std()), float((B @ perp).std())


def gd_min_norm(n=200, d=1000, steps=3000, seed=5):
    """n < d 时从 0 出发做梯度下降：迭代一直在 X 的行空间里，收敛到最小范数解（和伪逆一致）。"""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)) / np.sqrt(d); y = rng.standard_normal(n)
    L = np.linalg.eigvalsh(X @ X.T).max()
    b = np.zeros(d)
    for _ in range(steps):
        b -= X.T @ (X @ b - y) / L
    return float(np.abs(b - np.linalg.pinv(X) @ y).max()), float(np.abs(X @ b - y).max())


def cg_trace(A, b):
    """共轭梯度解 A x = b（A 对称正定），返回每一步的 x。"""
    x = np.zeros(len(b)); r = b.astype(float).copy(); p = r.copy(); rs = r @ r; out = [x.copy()]
    for _ in range(len(b)):
        Ap = A @ p; a = rs / (p @ Ap)
        x = x + a * p; r = r - a * Ap; out.append(x.copy())
        rs_new = r @ r
        if rs_new < 1e-30:
            break
        p = r + rs_new / rs * p; rs = rs_new
    return out
