"""第 92 题：OLS 和岭回归的 R² 能不能是负的。

R² 一律按 1 − SSE/SST 算，SST = Σ(y − ȳ)²（用 y 自己的均值，sklearn 的 r2_score 也是这样）。

  normals(seed, n)              splitmix64 + Box–Muller（向量化，和 C++ 一致）
  make_offset_data(n, seed)     y 的均值离 0 很远的一元数据：y = 5 + 0.3x + ε
  r2(y, yhat)                   1 − SSE/SST
  ols_fit(X, y, intercept)      带 / 不带截距的 OLS
  ridge_centered(X, y, lam)     截距不惩罚：先中心化，再对斜率做岭回归，截距 = ȳ − x̄ᵀβ
  ridge_all(X, y, lam)          截距也惩罚：在 [1, X] 上对所有系数做岭回归（不中心化）
  ridge_path(X, y, lams)        两种岭回归在一串 λ 上的样本内 R²，以及“SSE + λ‖β‖² ≤ SST”是否成立
  random_ols_min_r2(...)        很多随机数据集上，带截距的 OLS 的样本内 R² 最小是多少
  oos_experiment(...)           特征很多、样本很少时，样本外 R² 随 λ 的变化（两种“均值”的定义）
  fixed_coef_r2(...)            系数不是估出来的（按理论固定），R² 可以是负的
"""
import numpy as np

MASK = np.uint64(0xFFFFFFFFFFFFFFFF)
GOLDEN = np.uint64(0x9E3779B97F4A7C15)


def splitmix64(seed, n):
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def normals(seed, n):
    o = splitmix64(seed, 2 * n)
    u1 = ((o[0::2] >> np.uint64(11)).astype(np.float64) + 1.0) * 2.0 ** -53
    u2 = (o[1::2] >> np.uint64(11)).astype(np.float64) * 2.0 ** -53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def make_offset_data(n=40, seed=1, mean=5.0, slope=0.3):
    z = normals(seed, 2 * n)
    x = z[:n]
    return x, mean + slope * x + z[n:]


def r2(y, yhat):
    return 1.0 - np.sum((y - yhat) ** 2) / np.sum((y - np.mean(y)) ** 2)


def ols_fit(X, y, intercept=True):
    X = np.atleast_2d(X.T).T
    A = np.c_[np.ones(len(y)), X] if intercept else X
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    return b, A @ b


def ridge_centered(X, y, lam):
    X = np.atleast_2d(X.T).T
    xm, ym = X.mean(0), y.mean()
    Xc, yc = X - xm, y - ym
    beta = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ yc)
    a = ym - xm @ beta
    return a, beta, a + X @ beta


def ridge_all(X, y, lam):
    X = np.atleast_2d(X.T).T
    A = np.c_[np.ones(len(y)), X]
    b = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y)
    return b, A @ b


def ridge_path(X, y, lams):
    X = np.atleast_2d(X.T).T
    sst = np.sum((y - y.mean()) ** 2)
    rows = []
    for lam in lams:
        a, beta, yh = ridge_centered(X, y, lam)
        sse = np.sum((y - yh) ** 2)
        b2, yh2 = ridge_all(X, y, lam)
        rows.append(dict(lam=lam, r2_c=1 - sse / sst, ok=sse + lam * beta @ beta <= sst + 1e-9,
                         a_c=a, beta_c=beta, r2_all=r2(y, yh2), a_all=b2[0], beta_all=b2[1:]))
    return rows


def random_ols_min_r2(reps=20000, n=10, p=3, seed=5):
    rng = np.random.default_rng(seed)
    worst = 1.0
    for _ in range(reps):
        X = rng.standard_normal((n, p)) * rng.exponential(1, p)
        y = rng.standard_normal(n) * 3 + rng.normal(0, 10)
        worst = min(worst, r2(y, ols_fit(X, y)[1]))
    return worst


def oos_experiment(n_train=60, n_test=2000, p=40, k_true=5, signal=0.3, seed=9, lams=None):
    """y = Σ_{j<k_true} signal·x_j + ε；训练集小、特征多。样本外 R² 两种定义：
    分母用测试集自己的均值（sklearn 的 r2_score）或训练集的均值（金融里常用的样本外 R²）。"""
    rng = np.random.default_rng(seed)
    beta = np.r_[np.full(k_true, signal), np.zeros(p - k_true)]
    Xtr, Xte = rng.standard_normal((n_train, p)), rng.standard_normal((n_test, p))
    ytr = 0.2 + Xtr @ beta + rng.standard_normal(n_train)
    yte = 0.2 + Xte @ beta + rng.standard_normal(n_test)
    if lams is None:
        lams = np.logspace(-3, 4, 36)
    rows = []
    for lam in lams:
        a, b, _ = ridge_centered(Xtr, ytr, lam)
        pred = a + Xte @ b
        sse = np.sum((yte - pred) ** 2)
        rows.append((lam, r2(ytr, a + Xtr @ b), 1 - sse / np.sum((yte - yte.mean()) ** 2),
                     1 - sse / np.sum((yte - ytr.mean()) ** 2)))
    return rows


def fixed_coef_r2(n=250, seed=4):
    """两只股票，A 对 B 的真实斜率是 0.5；有人沿用别的时期的 1.2，用 1.2·B 去“解释” A。"""
    z = normals(seed, 2 * n)
    b = z[:n]
    a = 0.5 * b + 0.6 * z[n:]
    return r2(a, 1.2 * b), r2(a, ols_fit(b, a)[1])



def adj_r2_null(n=20, k=5, reps=20000, seed=3):
    """纯噪声：y 和 k 个特征都无关，带截距的 OLS。返回 (R² 的平均, 理论 k/(n−1), 调整 R² 的平均, 调整 R² 为负的比例)。"""
    rng = np.random.default_rng(seed)
    r2s = np.empty(reps)
    for t in range(reps):
        X, y = rng.standard_normal((n, k)), rng.standard_normal(n)
        r2s[t] = r2(y, ols_fit(X, y)[1])
    adj = 1 - (1 - r2s) * (n - 1) / (n - k - 1)
    return float(r2s.mean()), k / (n - 1), float(adj.mean()), float(np.mean(adj < 0))


def oos_noise(n, p, reps=2000, seed=0, n_test=5000):
    """纯噪声（σ = 1）上带截距的 OLS，样本外 R²（分母用真实方差 1）的平均，和近似公式 −(1/n + p/(n−p−2))。"""
    rng = np.random.default_rng(seed)
    v = np.empty(reps)
    for t in range(reps):
        X, y = rng.standard_normal((n, p)), rng.standard_normal(n)
        b, _ = ols_fit(X, y)
        Xt, yt = rng.standard_normal((n_test, p)), rng.standard_normal(n_test)
        v[t] = 1 - np.mean((yt - b[0] - Xt @ b[1:]) ** 2)
    return float(v.mean()), float(np.median(v)), -(1 / n + p / (n - p - 2))


def lasso_r2(X, y, alphas):
    """Lasso 的样本内 R²：截距不惩罚（fit_intercept=True）对比“自己加一列 1、fit_intercept=False”（截距被惩罚）。"""
    from sklearn.linear_model import Lasso
    X = np.atleast_2d(X.T).T
    A = np.c_[np.ones(len(y)), X]
    rows = []
    for al in alphas:
        m1 = Lasso(alpha=al, fit_intercept=True, max_iter=100000, tol=1e-10).fit(X, y)
        m2 = Lasso(alpha=al, fit_intercept=False, max_iter=100000, tol=1e-10).fit(A, y)
        rows.append((al, r2(y, m1.predict(X)), r2(y, m2.predict(A)), float(m2.coef_[0])))
    return rows

if __name__ == "__main__":
    x, y = make_offset_data()
    print("OLS 有截距", r2(y, ols_fit(x, y)[1]), "无截距", r2(y, ols_fit(x, y, False)[1]))
    for r in ridge_path(x, y, [0, 1, 10, 100, 1000]):
        print(r["lam"], round(r["r2_c"], 4), r["ok"], round(r["r2_all"], 4), round(r["a_all"], 3))
    print(random_ols_min_r2(2000))
    for r in oos_experiment()[::5]:
        print([round(v, 4) for v in r])
    print(fixed_coef_r2())
