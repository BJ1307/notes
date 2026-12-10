"""第 59 题：正则化——目的、做法，Ridge 和 OLS 比、Lasso 和 Ridge 比。

两个目标函数（本页统一用这两种写法）：
  Ridge：‖y − Xβ‖² + λ‖β‖²             闭式解 β = (XᵀX + λI)⁻¹Xᵀy
  Lasso：(1/2n)‖y − Xβ‖² + λ‖β‖₁       没有闭式解，用坐标下降 + 软阈值
两种都先把 X 的每一列标准化（均值 0、(1/n)Σx² = 1），y 去均值，截距不惩罚（等于 ȳ）。
随机数用 splitmix64 + Box–Muller，和 C++ 版本逐位相同。
"""
import numpy as np

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)
TWO53 = 2.0 ** -53


def splitmix64(seed, n):
    """第 i 个随机数 = 把 seed + i·GOLDEN 搅拌三次（uint64 溢出就是对 2^64 取模）。"""
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        return z ^ (z >> np.uint64(31))


def normals(seed, n):
    """n 个标准正态数（Box–Muller）。"""
    o = splitmix64(seed, 2 * n)
    u1 = ((o[0::2] >> np.uint64(11)).astype(np.float64) + 1.0) * TWO53
    u2 = (o[1::2] >> np.uint64(11)).astype(np.float64) * TWO53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def standardize(X):
    """每列减均值、除以 sqrt((1/n)Σ(x − x̄)²)。返回 (Z, 均值, 标准差)。"""
    mu = X.mean(axis=0)
    sd = np.sqrt(((X - mu) ** 2).mean(axis=0))
    return (X - mu) / sd, mu, sd


def ridge(Z, yc, lam):
    """Ridge：解 (ZᵀZ + λI) β = Zᵀy。Z 已标准化、yc 已去均值。"""
    p = Z.shape[1]
    return np.linalg.solve(Z.T @ Z + lam * np.eye(p), Z.T @ yc)


def soft_threshold(z, g):
    """软阈值 S(z, γ) = sign(z)·max(|z| − γ, 0)：先往 0 挪 γ，越过 0 就停在 0。"""
    return np.sign(z) * np.maximum(np.abs(z) - g, 0.0)


def lasso_cd(Z, yc, lam, beta0=None, tol=1e-12, max_sweeps=100000):
    """Lasso 坐标下降：每次只动一个系数，其余固定，这一维的最优解就是软阈值。
    Z 的每列满足 (1/n)Σz² = 1，所以第 j 维的更新是 β_j = S((1/n) z_jᵀ(r + z_j β_j), λ)。"""
    n, p = Z.shape
    beta = np.zeros(p) if beta0 is None else beta0.astype(float).copy()
    r = yc - Z @ beta                                   # 当前残差
    for _ in range(max_sweeps):
        biggest = 0.0
        for j in range(p):
            old = beta[j]
            rho = Z[:, j] @ r / n + old                 # 把第 j 个变量的贡献加回来，再看它和残差的相关
            new = np.sign(rho) * max(abs(rho) - lam, 0.0)
            if new != old:
                r -= Z[:, j] * (new - old)              # 增量更新残差，不用每次重算 Zβ
                beta[j] = new
                biggest = max(biggest, abs(new - old))
        if biggest < tol:                               # 一整轮都几乎没动：收敛
            break
    return beta


def lasso_path(Z, yc, lams):
    """从大 λ 到小 λ 依次求解，每次用上一个解当起点（warm start），快很多。"""
    out, b = [], np.zeros(Z.shape[1])
    for lam in lams:
        b = lasso_cd(Z, yc, lam, beta0=b, tol=1e-9)
        out.append(b.copy())
    return np.array(out)


def lambda_max(Z, yc):
    """λ ≥ max_j |(1/n) z_jᵀy| 时 Lasso 的解全是 0。"""
    return np.max(np.abs(Z.T @ yc)) / Z.shape[0]


def design(n, p, rho, seed):
    """n×p 的特征矩阵，任意两列的相关系数都是 rho（共同因子 + 独立部分）。"""
    z = normals(seed, n * (p + 1)).reshape(n, p + 1)
    return np.sqrt(rho) * z[:, :1] + np.sqrt(1 - rho) * z[:, 1:]


def bias_variance(Z, beta, sigma, lams):
    """固定设计：β̂(λ) = (ZᵀZ + λI)⁻¹Zᵀ(Zβ + ε)。返回每个 λ 的 (偏差², 方差之和, 系数 MSE)。
    E β̂ = A ZᵀZ β，Var β̂ = σ² A ZᵀZ A，其中 A = (ZᵀZ + λI)⁻¹。"""
    G = Z.T @ Z
    rows = []
    for lam in lams:
        A = np.linalg.inv(G + lam * np.eye(len(beta)))
        bias2 = float(np.sum((A @ G @ beta - beta) ** 2))
        var = float(sigma ** 2 * np.trace(A @ G @ A))
        rows.append((bias2, var, bias2 + var))
    return np.array(rows)


def bias_variance_mc(Z, beta, sigma, lams, reps, seed):
    """同一个固定设计，重抽 reps 次噪声，经验地算偏差² 和方差，用来核对公式。"""
    n, p = Z.shape
    eps = sigma * normals(seed, reps * n).reshape(reps, n)
    Y = Z @ beta + eps                                    # 每一行是一份 y
    out = []
    for lam in lams:
        B = np.linalg.solve(Z.T @ Z + lam * np.eye(p), Z.T @ (Y - Y.mean(axis=1, keepdims=True)).T).T
        m = B.mean(axis=0)
        out.append((float(np.sum((m - beta) ** 2)), float(np.sum(B.var(axis=0)))))
    return np.array(out)


def ols_vs_ridge_pred(n, p, rho, beta, sigma, lams, reps, seed):
    """每次：抽训练集 → 拟合 → 在 2000 个新样本上算预测 MSE。返回每个 λ 的平均测试 MSE（λ=0 即 OLS）。"""
    Xt = design(2000, p, rho, seed + 10_000)
    yt = Xt @ beta + sigma * normals(seed + 20_000, 2000)
    mse = np.zeros(len(lams))
    for r in range(reps):
        X = design(n, p, rho, seed + r)
        y = X @ beta + sigma * normals(seed + 5_000 + r, n)
        mu, ym = X.mean(axis=0), y.mean()
        for k, lam in enumerate(lams):
            b = np.linalg.solve((X - mu).T @ (X - mu) + lam * np.eye(p), (X - mu).T @ (y - ym))
            mse[k] += np.mean((yt - (ym + (Xt - mu) @ b)) ** 2)
    return mse / reps


def sparse_vs_dense(n, p, k_nonzero, reps, seed, lams_r, lams_l):
    """真系数稀疏（k 个非零）或稠密（全部非零但很小）时，Ridge 和 Lasso 各自在最好 λ 下的测试 MSE。"""
    res = {}
    for kind in ("sparse", "dense"):
        beta = np.zeros(p)
        if kind == "sparse":
            beta[:k_nonzero] = 1.0
        else:
            beta[:] = np.sqrt(k_nonzero / p)              # 总信号强度 ‖β‖² 相同
        Xt = design(1000, p, 0.3, seed + 7)
        yt = Xt @ beta + normals(seed + 8, 1000)
        er, el = np.zeros(len(lams_r)), np.zeros(len(lams_l))
        for r in range(reps):
            X = design(n, p, 0.3, seed + 100 + r)
            y = X @ beta + normals(seed + 300 + r, n)
            Z, mu, sd = standardize(X)
            yc = y - y.mean()
            Zt = (Xt - mu) / sd
            for k, lam in enumerate(lams_r):
                er[k] += np.mean((yt - y.mean() - Zt @ ridge(Z, yc, lam)) ** 2)
            for k, b in enumerate(lasso_path(Z, yc, lams_l)):
                el[k] += np.mean((yt - y.mean() - Zt @ b) ** 2)
        res[kind] = (er / reps, el / reps)
    return res


def correlated_pair(n, seed, noise=0.02):
    """两个几乎一样的特征：x₂ = x₁ + 0.02·噪声；真实 y = x₁ + x₂ + 噪声。看 Ridge 和 Lasso 怎么分配系数。"""
    z = normals(seed, 3 * n).reshape(3, n)
    x1 = z[0]
    x2 = z[0] + noise * z[1]
    y = x1 + x2 + z[2]
    return np.column_stack([x1, x2]), y


def blocked_cv_ridge(X, y, lams, folds=5):
    """时间序列交叉验证（扩张窗口）：只用过去的数据训练，在紧接着的下一段上测。"""
    n = len(y)
    edges = np.linspace(0, n, folds + 2).astype(int)      # 第一段只当训练，之后每段轮流当验证
    err = np.zeros(len(lams))
    for f in range(1, folds + 1):
        tr, va = slice(0, edges[f]), slice(edges[f], edges[f + 1])
        Z, mu, sd = standardize(X[tr])
        ym = y[tr].mean()
        for k, lam in enumerate(lams):
            b = ridge(Z, y[tr] - ym, lam)
            err[k] += np.mean((y[va] - ym - ((X[va] - mu) / sd) @ b) ** 2)
    return err / folds


if __name__ == "__main__":
    X = design(60, 8, 0.6, 1)
    beta = np.array([1.5, -1.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0])
    y = X @ beta + normals(2, 60)
    Z, mu, sd = standardize(X)
    yc = y - y.mean()
    print("OLS  :", ridge(Z, yc, 0.0).round(4))
    print("Ridge:", ridge(Z, yc, 10.0).round(4))
    print("Lasso:", lasso_cd(Z, yc, 0.1).round(4))
