"""第 338 题（citsec onsite，QR 一面）：线性回归连环问。数据是模拟的。

闭式解 → 多重共线性 → 怎么丢特征 → 岭回归闭式解 → Lasso 为什么能出 0、怎么算（坐标下降）、
不可导怎么办 → 为什么样本方差除以 n − 1。
"""
import numpy as np

NAMES = ["x1", "x2", "x3", "x4", "x5", "x6"]
BETA = np.array([1.0, 0.0, 0.5, 0.0, -0.8, 0.0])   # 真实系数：x2、x4、x6 没用


def make_data(n=200, seed=0):
    """x2 ≈ x1（相关约 0.95），x4 ≈ x3（相关约 0.9），x5、x6 和别的无关；y = Xβ + 噪声。全部标准化。"""
    rng = np.random.default_rng(seed)
    z1, z3 = rng.standard_normal(n), rng.standard_normal(n)
    X = np.column_stack([z1, 0.95 * z1 + np.sqrt(1 - 0.95**2) * rng.standard_normal(n),
                         z3, 0.9 * z3 + np.sqrt(1 - 0.81) * rng.standard_normal(n),
                         rng.standard_normal(n), rng.standard_normal(n)])
    X = (X - X.mean(0)) / X.std(0)
    y = X @ BETA + rng.standard_normal(n)
    return X, y - y.mean()


def ols(X, y):
    return np.linalg.solve(X.T @ X, X.T @ y)


def ridge(X, y, lam):
    """岭回归闭式解 (XᵀX + λI)⁻¹Xᵀy（数据已中心化，不需要截距）。"""
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def vif(X):
    """方差膨胀因子：VIF_j = 1/(1 − R_j²)，R_j² 是 x_j 对其余特征回归的 R²；等于 (相关矩阵的逆) 的对角线。"""
    C = np.corrcoef(X, rowvar=False)
    return np.diag(np.linalg.inv(C))


def drop_by_vif(X, names, thresh=5.0):
    """反复去掉 VIF 最大的那个，直到全部低于门槛。"""
    keep = list(range(X.shape[1])); steps = []
    while True:
        v = vif(X[:, keep])
        if v.max() < thresh:
            return keep, steps
        j = keep[int(v.argmax())]
        steps.append((names[j], float(v.max())))
        keep.remove(j)


def drop_by_corr(X, y, names, thresh=0.8):
    """相关矩阵法：|corr| 超过门槛的每一对里，留下和 y 相关更大的那个。"""
    C = np.corrcoef(X, rowvar=False); ry = np.abs([np.corrcoef(X[:, j], y)[0, 1] for j in range(X.shape[1])])
    drop = set()
    for i in range(X.shape[1]):
        for j in range(i + 1, X.shape[1]):
            if abs(C[i, j]) > thresh and i not in drop and j not in drop:
                drop.add(j if ry[i] >= ry[j] else i)
    return [j for j in range(X.shape[1]) if j not in drop]


def soft(z, t):
    return np.sign(z) * max(abs(z) - t, 0.0)


def lasso_cd(X, y, lam, iters=500, tol=1e-12):
    """循环坐标下降：目标 (1/2n)‖y − Xβ‖² + λ‖β‖₁。每次只动 β_j，一维问题的精确解是软阈值。"""
    n, p = X.shape
    beta = np.zeros(p); r = y.copy(); col = (X**2).sum(0) / n
    for it in range(iters):
        delta = 0.0
        for j in range(p):
            old = beta[j]
            z = X[:, j] @ r / n + col[j] * old              # 把 β_j 的贡献加回去之后的内积
            beta[j] = soft(z, lam) / col[j]
            r -= X[:, j] * (beta[j] - old)
            delta = max(delta, abs(beta[j] - old))
        if delta < tol:
            return beta, it + 1
    return beta, iters


def lasso_subgradient(X, y, lam, steps=20_000, lr=0.5):
    """次梯度下降（|β| 在 0 处用 sign(0) = 0）：能收敛到附近，但系数在 0 附近来回跳，几乎不会恰好是 0。"""
    n, p = X.shape; beta = np.zeros(p)
    for k in range(steps):
        g = -X.T @ (y - X @ beta) / n + lam * np.sign(beta)
        beta -= lr / np.sqrt(k + 1) * g
    return beta


def lasso_ista(X, y, lam, steps=3000):
    """近端梯度（ISTA）：先对平滑部分走一步梯度，再做一次软阈值；能得到精确的 0。"""
    n, p = X.shape; beta = np.zeros(p)
    L = np.linalg.eigvalsh(X.T @ X / n).max()
    for _ in range(steps):
        z = beta + X.T @ (y - X @ beta) / n / L
        beta = np.sign(z) * np.maximum(np.abs(z) - lam / L, 0)
    return beta


def kkt_gap(X, y, beta, lam):
    """最优性条件：β_j ≠ 0 时 X_jᵀr/n = λ·sign(β_j)；β_j = 0 时 |X_jᵀr/n| ≤ λ。返回违反的最大量。"""
    g = X.T @ (y - X @ beta) / len(y)
    nz = beta != 0
    return max(np.abs(g[nz] - lam * np.sign(beta[nz])).max(initial=0), (np.abs(g[~nz]) - lam).max(initial=-1))


def bootstrap_coefs(X, y, fit, B=300, seed=0):
    """有放回地重抽样本，看系数的波动。"""
    rng = np.random.default_rng(seed); n = len(y)
    out = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        Xi, yi = X[i] - X[i].mean(0), y[i] - y[i].mean()
        out.append(fit(Xi, yi))
    return np.array(out)


def variance_bias(n, trials=200_000, seed=0):
    """正态样本：除以 n 和除以 n − 1 的样本方差的平均（真方差 1）。"""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((trials, n))
    ss = ((x - x.mean(1, keepdims=True)) ** 2).sum(1)
    return (ss / n).mean(), (ss / (n - 1)).mean()


def test_mse(keep, n_test=50_000, seed=1):
    """在新的一批数据（同样的生成方式）上，用训练集拟合的 OLS（只用 keep 里的特征）算预测的均方误差。"""
    X, y = make_data()
    b = ols(X[:, keep], y)
    Xt, yt = make_data(n_test, seed)
    return float(((yt - Xt[:, keep] @ b) ** 2).mean())


def cd_trace(X, y, lam, sweeps=(1, 2, 3, 5, 10, 50)):
    """坐标下降每轮（把 6 个坐标各更新一次）结束时的系数。"""
    n, p = X.shape
    beta = np.zeros(p); r = y.copy(); col = (X**2).sum(0) / n
    out = {0: beta.copy()}
    for it in range(1, max(sweeps) + 1):
        for j in range(p):
            old = beta[j]
            z = X[:, j] @ r / n + col[j] * old
            beta[j] = soft(z, lam) / col[j]
            r -= X[:, j] * (beta[j] - old)
        if it in sweeps:
            out[it] = beta.copy()
    return out


def subgradient_trace(X, y, lam, j=3, steps=20_000, lr=0.5, last=12):
    """次梯度下降最后 last 步里第 j 个系数的值：在 0 两边来回跳。"""
    n, p = X.shape; beta = np.zeros(p); tr = []
    for k in range(steps):
        g = -X.T @ (y - X @ beta) / n + lam * np.sign(beta)
        beta -= lr / np.sqrt(k + 1) * g
        tr.append(beta[j])
    return np.array(tr[-last:])


def corner_fraction(trials=2000, seed=3, m=20_000):
    """随机的椭圆（中心在菱形外、形状随机）：L1 约束下的解落在菱形顶点（某个系数恰好是 0）的比例。"""
    rng = np.random.default_rng(seed)
    th = np.linspace(0, 2 * np.pi, 4 * m, endpoint=False)
    d = np.column_stack([np.cos(th), np.sin(th)]); d /= np.abs(d).sum(1, keepdims=True)
    hits = 0
    for _ in range(trials):
        rho = rng.uniform(-0.8, 0.8); A = np.array([[1, rho], [rho, 1]])
        c = rng.standard_normal(2); c *= rng.uniform(1.2, 3) / np.abs(c).sum()
        q = np.einsum("ni,ij,nj->n", d - c, A, d - c)
        k = int(q.argmin())
        hits += (k % m == 0)
    return hits / trials
