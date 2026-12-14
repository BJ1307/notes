"""第 91 题：回归里的原假设怎么设、显著性水平怎么选；线性回归最大似然的解析解；R² 怎么求。

模型：y = Xβ + ε，ε ~ N(0, σ² I)，X 是 n × p（第一列是 1，对应截距）。

  normals(seed, n)          splitmix64 + Box–Muller（和 C++ 逐位一致）
  make_data(n, beta, sigma, seed)    生成 X（截距 + p−1 个标准正态）和 y
  ols(X, y)                 闭式解 β̂ = (XᵀX)⁻¹Xᵀy（用 Cholesky 解正规方程）
  loglik(X, y, beta, s2)    正态线性模型的对数似然
  mle_numeric(X, y)         不用公式，直接数值最大化对数似然（检验闭式解）
  fit(X, y)                 一次算出：β̂、σ̂²(MLE)=SSE/n、s²=SSE/(n−p)、标准误、t、p 值、R² 的四种算法、
                            调整 R²、F、似然比、最大对数似然
  t_test(fit, j, b0)        H0: β_j = b0 的 t 检验
  wald_linear(X, y, R, r)   H0: Rβ = r 的 F 检验（联合检验）
  lr_test(X, y, drop)       去掉某几列（H0: 它们的系数 = 0）的似然比检验
  multiple_testing(...)     很多候选信号同时检验：不同 α、Bonferroni、BH 下的发现数、假发现数、检验力
  expected_value_vs_alpha(...)  决策角度选 α：假阳性有成本、真阳性有收益时，期望净值随 α 的变化
  mle_s2_bias(n, p, reps)   σ̂²(MLE) 的偏差：期望 = σ²(n−p)/n
"""
from math import erf, exp, log, pi, sqrt

import numpy as np
from scipy import optimize, stats

MASK = (1 << 64) - 1


def normals(seed, n):
    """splitmix64 产生 64 位整数，Box–Muller 变成标准正态。和 C++ 版本逐位一致。"""
    out, s, i = np.empty(n), seed & MASK, 0
    while i < n:
        vals = []
        for _ in range(2):
            s = (s + 0x9E3779B97F4A7C15) & MASK
            z = s
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
            vals.append(z ^ (z >> 31))
        u1 = ((vals[0] >> 11) + 1) * 2.0 ** -53
        u2 = (vals[1] >> 11) * 2.0 ** -53
        out[i] = sqrt(-2.0 * log(u1)) * np.cos(2.0 * pi * u2)
        i += 1
    return out


def make_data(n, beta, sigma, seed):
    beta = np.asarray(beta, float)
    p = len(beta)
    z = normals(seed, n * p)
    X = np.ones((n, p))
    X[:, 1:] = z[: n * (p - 1)].reshape(n, p - 1)
    y = X @ beta + sigma * z[n * (p - 1):]
    return X, y


def ols(X, y):
    L = np.linalg.cholesky(X.T @ X)               # XᵀX = LLᵀ
    return np.linalg.solve(L.T, np.linalg.solve(L, X.T @ y))


def loglik(X, y, beta, s2):
    r = y - X @ beta
    n = len(y)
    return -0.5 * n * log(2 * pi * s2) - (r @ r) / (2 * s2)


def mle_numeric(X, y):
    """把 (β, log σ²) 一起交给 BFGS 去最大化对数似然，不用任何公式。"""
    p = X.shape[1]
    nll = lambda th: -loglik(X, y, th[:p], exp(th[p]))
    res = optimize.minimize(nll, np.zeros(p + 1), method="BFGS", options={"gtol": 1e-10})
    return res.x[:p], exp(res.x[p]), -res.fun


def fit(X, y):
    n, p = X.shape
    b = ols(X, y)
    yhat = X @ b
    r = y - yhat
    sse = r @ r
    sst = np.sum((y - y.mean()) ** 2)
    ssr = np.sum((yhat - y.mean()) ** 2)
    s2_mle, s2 = sse / n, sse / (n - p)
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    t = b / se
    pv = 2 * stats.t.sf(np.abs(t), n - p)
    ll1 = loglik(X, y, b, s2_mle)                  # 最大对数似然 = −n/2·(log(2π·SSE/n) + 1)
    ll0 = loglik(np.ones((n, 1)), y, np.array([y.mean()]), sst / n)   # 只有截距的模型
    r2 = 1 - sse / sst
    return {
        "beta": b, "resid": r, "yhat": yhat, "sse": sse, "sst": sst, "ssr": ssr,
        "s2_mle": s2_mle, "s2": s2, "se": se, "t": t, "pval": pv, "cov": cov,
        "R2": r2,
        "R2_ssr": ssr / sst,
        "R2_corr": np.corrcoef(y, yhat)[0, 1] ** 2,
        "R2_lik": 1 - exp(-2 * (ll1 - ll0) / n),
        "adjR2": 1 - (1 - r2) * (n - 1) / (n - p),
        "F": (r2 / (p - 1)) / ((1 - r2) / (n - p)) if p > 1 else float("nan"),
        "LR": 2 * (ll1 - ll0), "ll1": ll1, "ll0": ll0, "n": n, "p": p,
    }


def t_test(f, j, b0=0.0):
    t = (f["beta"][j] - b0) / f["se"][j]
    df = f["n"] - f["p"]
    return t, 2 * stats.t.sf(abs(t), df)


def wald_linear(X, y, R, r):
    """H0: Rβ = r。F = (Rβ̂ − r)ᵀ[R(XᵀX)⁻¹Rᵀ]⁻¹(Rβ̂ − r)/q ÷ s²，自由度 (q, n−p)。"""
    f = fit(X, y)
    R, r = np.atleast_2d(R).astype(float), np.atleast_1d(r).astype(float)
    d = R @ f["beta"] - r
    q = R.shape[0]
    M = R @ np.linalg.inv(X.T @ X) @ R.T
    F = float(d @ np.linalg.solve(M, d) / q / f["s2"])
    return F, float(stats.f.sf(F, q, f["n"] - f["p"]))


def lr_test(X, y, drop):
    """H0：列 drop 的系数都是 0。LR = 2(ℓ_大 − ℓ_小) = n·log(SSE_小/SSE_大)，近似服从 χ²(len(drop))。"""
    keep = [j for j in range(X.shape[1]) if j not in drop]
    big, small = fit(X, y), fit(X[:, keep], y)
    LR = len(y) * log(small["sse"] / big["sse"])
    return LR, float(stats.chi2.sf(LR, len(drop)))


def multiple_testing(m=1000, frac_true=0.1, n=250, ic=0.15, seed=7, alphas=(0.05, 0.01, 0.001)):
    """m 个候选信号，其中 frac_true 是真的（和收益的相关系数 = ic），其余是纯噪声。
    每个信号用 n 天的数据做一元回归的 t 检验。返回各种门槛下的 (发现数, 假发现数, 检验力, 假发现比例)。"""
    rng = np.random.default_rng(seed)
    k = int(m * frac_true)
    rho = np.r_[np.full(k, ic), np.zeros(m - k)]
    x = rng.standard_normal((m, n))
    y = rho[:, None] * x + np.sqrt(1 - rho[:, None] ** 2) * rng.standard_normal((m, n))
    xc, yc = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
    r = np.sum(xc * yc, 1) / np.sqrt(np.sum(xc ** 2, 1) * np.sum(yc ** 2, 1))
    t = r * np.sqrt(n - 2) / np.sqrt(1 - r ** 2)
    p = 2 * stats.t.sf(np.abs(t), n - 2)
    is_true = np.arange(m) < k
    out = []

    def summarize(name, rej):
        d, fd = int(rej.sum()), int((rej & ~is_true).sum())
        out.append((name, d, fd, (rej & is_true).sum() / k, fd / d if d else 0.0))

    for a in alphas:
        summarize(f"α = {a}", p < a)
    summarize("Bonferroni（α = 0.05/m）", p < 0.05 / m)
    order = np.argsort(p)                         # Benjamini–Hochberg，FDR = 5%
    thresh = 0.05 * np.arange(1, m + 1) / m
    below = np.nonzero(p[order] <= thresh)[0]
    rej = np.zeros(m, bool)
    if len(below):
        rej[order[: below[-1] + 1]] = True
    summarize("BH（FDR = 5%）", rej)
    return out, p, is_true


def expected_value_vs_alpha(p, is_true, gain=1.0, cost=0.5, alphas=None):
    """上线一个真信号赚 gain，上线一个假信号亏 cost（交易成本、占用风险预算）。按 p < α 上线。"""
    if alphas is None:
        alphas = np.logspace(-6, 0, 61)
    vals = [gain * np.sum((p < a) & is_true) - cost * np.sum((p < a) & ~is_true) for a in alphas]
    return np.asarray(alphas), np.asarray(vals, float)


def mle_s2_bias(n=20, p=3, reps=20000, seed=11, sigma=1.0):
    rng = np.random.default_rng(seed)
    X = np.c_[np.ones(n), rng.standard_normal((n, p - 1))]
    H = X @ np.linalg.solve(X.T @ X, X.T)
    E = sigma * rng.standard_normal((reps, n))
    R = E - E @ H.T                               # 残差 = (I − H)ε，和真实 β 无关
    sse = np.sum(R ** 2, 1)
    return float(np.mean(sse / n)), float(np.mean(sse / (n - p))), sigma ** 2 * (n - p) / n



def trinity(X, y, drop):
    """H0：列 drop 的系数都是 0。线性回归里三种检验都只用两个残差平方和：
    W = n(SSE0 − SSE1)/SSE1，LR = n·log(SSE0/SSE1)，LM = n(SSE0 − SSE1)/SSE0。"""
    keep = [j for j in range(X.shape[1]) if j not in drop]
    s1, s0, n = fit(X, y)["sse"], fit(X[:, keep], y)["sse"], len(y)
    return n * (s0 - s1) / s1, n * log(s0 / s1), n * (s0 - s1) / s0


def lad(X, y):
    """最小绝对偏差：min Σ|y − Xβ|，写成线性规划。变量 [β, u, v]，y − Xβ = u − v，u, v ≥ 0，最小化 Σ(u + v)。"""
    from scipy.optimize import linprog
    n, p = X.shape
    c = np.r_[np.zeros(p), np.ones(2 * n)]
    A = np.c_[X, np.eye(n), -np.eye(n)]
    bounds = [(None, None)] * p + [(0, None)] * (2 * n)
    return linprog(c, A_eq=A, b_eq=y, bounds=bounds, method="highs").x[:p]


def lad_vs_ols(n=100, reps=1000, seed=5, errors="laplace"):
    """斜率的抽样方差：最小二乘（正态误差下的 MLE）对最小绝对偏差（拉普拉斯误差下的 MLE）。
    两种误差都标准化成方差 1。返回 (OLS 方差, LAD 方差)。"""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    X = np.c_[np.ones(n), x]
    bo, bl = [], []
    for _ in range(reps):
        if errors == "laplace":
            e = rng.laplace(0.0, 1 / np.sqrt(2), n)          # 尺度 b，方差 2b² = 1
        else:
            e = rng.standard_normal(n)
        y = 1.0 + 0.5 * x + e
        bo.append(np.linalg.lstsq(X, y, rcond=None)[0][1])
        bl.append(lad(X, y)[1])
    return float(np.var(bo)), float(np.var(bl))


def tost(est, se, delta, df):
    """等价性检验（两个单侧检验）：H0 是 |β| ≥ delta。两个单侧 p 值取较大的那个。"""
    p_low = stats.t.sf((est + delta) / se, df)                # H0: β ≤ −delta
    p_high = stats.t.cdf((est - delta) / se, df)              # H0: β ≥ +delta
    return float(max(p_low, p_high))

if __name__ == "__main__":
    X, y = make_data(200, [0.5, 1.0, 0.0], 2.0, 3)
    f = fit(X, y)
    print(f["beta"], f["s2_mle"], f["s2"], f["R2"], f["R2_ssr"], f["R2_corr"], f["R2_lik"])
    print(mle_numeric(X, y))
    print(t_test(f, 2), wald_linear(X, y, [[0, 1, 0], [0, 0, 1]], [0, 0]), lr_test(X, y, [1, 2]), f["F"])
    out, p, tr = multiple_testing()
    for o in out:
        print(o)
    print(mle_s2_bias())
