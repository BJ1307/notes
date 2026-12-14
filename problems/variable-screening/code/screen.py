"""第 96 题：1000 个变量的回归——逐个单变量回归筛选、降维和 PCA 的问题、高频里用 Ridge 还是 Lasso。"""
import time
from math import sqrt

import numpy as np
from scipy import stats
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import ElasticNet, Lasso, lasso_path

# ---------- 数据：10 年、1000 个特征，100 个相关块 ----------

GROUPS = {
    "level": [b * 10 for b in range(10)],                 # 块 0–9 的第 0 个：单独有用
    "spread": [b * 10 + m for b in range(10, 15) for m in (0, 1)],   # 块 10–14：两个成员之差有用
    "suppressor": [150, 151],                             # 151 单独看和 y 无关，但和 150 一起有用
    "decayed": [160],                                     # 只在前 3 年有用
}


def make_beta(p=1000):
    beta = np.zeros(p)
    beta[GROUPS["level"]] = 0.06
    for b in range(10, 15):
        beta[b * 10], beta[b * 10 + 1] = 0.15, -0.15
    beta[150], beta[151] = 0.2, -0.12                     # −0.12 = −0.2 × 0.6，让 cov(y, x151) = 0
    return beta


def make_x(rng, n, p=1000, block=10, rho=0.6):
    f = rng.standard_normal((n, p // block))              # 每块一个共同因子
    e = rng.standard_normal((n, p))
    return sqrt(rho) * np.repeat(f, block, axis=1) + sqrt(1 - rho) * e


def make_data(seed=0, years=10, per_year=600, n_test=20000, p=1000):
    rng = np.random.default_rng(seed)
    beta = make_beta(p)
    n = years * per_year
    X = make_x(rng, n, p)
    year = np.repeat(np.arange(years), per_year)
    y = X @ beta + 0.2 * X[:, 160] * (year < 3) + rng.standard_normal(n)
    Xte = make_x(rng, n_test, p)                          # “现在”：衰减的特征已经没用
    yte = Xte @ beta + rng.standard_normal(n_test)
    return dict(X=X, y=y, year=year, Xte=Xte, yte=yte, beta=beta)


def true_cov(p=1000, block=10, rho=0.6):
    S = np.full((block, block), rho) + (1 - rho) * np.eye(block)
    return np.kron(np.eye(p // block), S)


# ---------- 1000 个单变量回归 ----------

def univariate(X, y):
    n = len(y)
    xc, yc = X - X.mean(0), y - y.mean()
    sxx, sxy, syy = (xc * xc).sum(0), xc.T @ yc, yc @ yc
    slope = sxy / sxx
    r = sxy / np.sqrt(sxx * syy)
    t = r * np.sqrt((n - 2) / (1 - r * r))
    pval = 2 * stats.t.sf(np.abs(t), n - 2)
    return dict(slope=slope, intercept=y.mean() - slope * X.mean(0), r=r, t=t, p=pval)


class Stream:
    """一遍扫过数据：只存 n、Σx、Σx²、Σxy、Σy、Σy²，内存 O(p)。"""

    def __init__(self, p):
        self.n, self.sy, self.syy = 0, 0.0, 0.0
        self.sx, self.sxx, self.sxy = np.zeros(p), np.zeros(p), np.zeros(p)

    def update(self, Xc, yc):
        self.n += len(yc); self.sy += yc.sum(); self.syy += yc @ yc
        self.sx += Xc.sum(0); self.sxx += (Xc * Xc).sum(0); self.sxy += Xc.T @ yc

    def result(self):
        n = self.n
        cxx = self.sxx - self.sx ** 2 / n                  # Σ(x − x̄)²
        cxy = self.sxy - self.sx * self.sy / n             # Σ(x − x̄)(y − ȳ)
        cyy = self.syy - self.sy ** 2 / n
        slope = cxy / cxx
        r = cxy / np.sqrt(cxx * cyy)
        return dict(slope=slope, t=r * np.sqrt((n - 2) / (1 - r * r)))


def per_year_t(X, y, year):
    return np.array([univariate(X[year == k], y[year == k])["t"] for k in np.unique(year)])


def bh(pvals, q=0.05):
    m = len(pvals)
    order = np.argsort(pvals)
    ok = pvals[order] <= q * np.arange(1, m + 1) / m
    k = ok.nonzero()[0].max() + 1 if ok.any() else 0
    return np.sort(order[:k])


def ols_fit(X, y):
    A = np.c_[np.ones(len(y)), X]
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    return coef


def ols_pred(coef, X):
    return coef[0] + X @ coef[1:]


def r2(y, pred):
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def sis(X, y, d):
    return np.sort(np.argsort(-np.abs(univariate(X, y)["t"]))[:d])


def isis(X, y, d1, d2):
    s1 = sis(X, y, d1)
    res = y - ols_pred(ols_fit(X[:, s1], y), X[:, s1])     # 去掉已选变量能解释的部分
    t = np.abs(univariate(X, res)["t"]); t[s1] = 0
    return np.sort(np.r_[s1, np.argsort(-t)[:d2]])


# ---------- 各种方法：前 8 年训练、后 2 年验证选超参数，再用 10 年重训 ----------

def split(D, val_years=2):
    tr = D["year"] < D["year"].max() + 1 - val_years
    return tr, ~tr


def ridge_svd(X, y, lams):
    xm, ym = X.mean(0), y.mean()
    U, s, Vt = np.linalg.svd(X - xm, full_matrices=False)
    uy = U.T @ (y - ym)
    out = []
    for lam in lams:
        b = Vt.T @ (s / (s * s + lam) * uy)
        out.append((ym - xm @ b, b))
    return out


def pcr(X, y, ks):
    """主成分回归：只做一次 SVD，对每个 k 只用前 k 个主成分做回归。"""
    xm, ym = X.mean(0), y.mean()
    U, s, Vt = np.linalg.svd(X - xm, full_matrices=False)
    g = (U.T @ (y - ym)) / s                               # 在每个主成分上的回归系数
    out = []
    for k in ks:
        b = Vt[:k].T @ g[:k]
        out.append((ym - xm @ b, b))
    return out


def run_methods(D):
    X, y, Xte, yte = D["X"], D["y"], D["Xte"], D["yte"]
    tr, va = split(D)
    out = {}

    def add(name, fit, t0):
        a, b = fit
        out[name] = dict(r2=r2(yte, a + Xte @ b), k=int((np.abs(b) > 1e-10).sum()), sec=time.perf_counter() - t0)

    t0 = time.perf_counter(); c = ols_fit(X, y); add("OLS，全部 1000 个", (c[0], c[1:]), t0)
    for d in (20, 50, 100):
        t0 = time.perf_counter(); s = sis(X, y, d); c = ols_fit(X[:, s], y)
        b = np.zeros(X.shape[1]); b[s] = c[1:]; add(f"单变量排序取前 {d} 个，再 OLS", (c[0], b), t0)
    t0 = time.perf_counter(); s = bh(univariate(X, y)["p"], 0.05); c = ols_fit(X[:, s], y)
    b = np.zeros(X.shape[1]); b[s] = c[1:]; add(f"单变量 + BH（q = 5%）选出 {len(s)} 个，再 OLS", (c[0], b), t0)
    t0 = time.perf_counter(); s = isis(X, y, 30, 20); c = ols_fit(X[:, s], y)
    b = np.zeros(X.shape[1]); b[s] = c[1:]; add("迭代筛选（30 + 20 个），再 OLS", (c[0], b), t0)
    # Ridge
    t0 = time.perf_counter(); lams = np.logspace(1, 5, 25)
    fits = ridge_svd(X[tr], y[tr], lams)
    lam = lams[int(np.argmax([r2(y[va], a + X[va] @ b) for a, b in fits]))]
    add(f"Ridge（λ = {lam:.0f}）", ridge_svd(X, y, [lam])[0], t0)
    # Lasso
    t0 = time.perf_counter()
    alphas, coefs, _ = lasso_path(X[tr] - X[tr].mean(0), y[tr] - y[tr].mean(), alphas=40, eps=1e-3)
    sc = [r2(y[va], y[tr].mean() + (X[va] - X[tr].mean(0)) @ coefs[:, i]) for i in range(len(alphas))]
    al = alphas[int(np.argmax(sc))]
    m = Lasso(alpha=al, max_iter=5000).fit(X, y)
    add(f"Lasso（α = {al:.4f}）", (m.intercept_, m.coef_), t0)
    # PCR
    t0 = time.perf_counter(); ks = [5, 10, 20, 50, 100, 150, 200, 300, 500]
    sc = [r2(y[va], a + X[va] @ b) for a, b in pcr(X[tr], y[tr], ks)]
    k = ks[int(np.argmax(sc))]
    a, b = pcr(X, y, [k])[0]; out[f"主成分回归（{k} 个主成分）"] = dict(r2=r2(yte, a + Xte @ b), k=1000, sec=time.perf_counter() - t0)
    # PLS
    t0 = time.perf_counter(); ks2 = [1, 2, 3, 5, 8]
    sc = [r2(y[va], PLSRegression(k, scale=False).fit(X[tr], y[tr]).predict(X[va]).ravel()) for k in ks2]
    k2 = ks2[int(np.argmax(sc))]
    pl = PLSRegression(k2, scale=False).fit(X, y)
    out[f"偏最小二乘（{k2} 个成分）"] = dict(r2=r2(yte, pl.predict(Xte).ravel()), k=1000, sec=time.perf_counter() - t0)
    b = D["beta"]; out["真实系数（上限）"] = dict(r2=r2(yte, Xte @ b), k=int((b != 0).sum()), sec=0.0)
    return out


def recall(sel, groups=GROUPS):
    sel = set(sel.tolist())
    return {g: sum(i in sel for i in idx) for g, idx in groups.items()}


# ---------- PCA 的问题 ----------

def pcr_pls_curves(D, ks=(1, 2, 5, 10, 20, 50, 100, 150, 200, 300, 500)):
    X, y, Xte, yte = D["X"], D["y"], D["Xte"], D["yte"]
    pc = [r2(yte, a + Xte @ b) for a, b in pcr(X, y, ks)]
    pk = [k for k in ks if k <= 20]
    pls = [r2(yte, PLSRegression(k, scale=False).fit(X, y).predict(Xte).ravel()) for k in pk]
    return list(ks), pc, pk, pls


def eigvals(X):
    Xc = X - X.mean(0)
    return np.linalg.eigvalsh(Xc.T @ Xc / (len(X) - 1))[::-1]


def mp_bounds(gamma, sigma2):
    return sigma2 * (1 - sqrt(gamma)) ** 2, sigma2 * (1 + sqrt(gamma)) ** 2


def pc_stability(seed=1, n=3000, p=1000):
    """两段独立数据各做一次 PCA：单个主成分对不上，但前 100 个张成的子空间对得上。"""
    rng = np.random.default_rng(seed)
    out = {}
    for name, glob in (("100 个块因子，强度相同", 0.0), ("再加一个更强的全局因子", 0.5)):
        V = []
        for _ in range(2):
            X = make_x(rng, n, p)
            if glob:
                X = X + sqrt(glob) * rng.standard_normal((n, 1))
            Xc = X - X.mean(0)
            w, v = np.linalg.eigh(Xc.T @ Xc / n)
            V.append(v[:, ::-1][:, :100])
        cos1 = abs(V[0][:, 0] @ V[1][:, 0])
        sv = np.linalg.svd(V[0].T @ V[1], compute_uv=False)  # 主角度的余弦
        out[name] = dict(cos_pc1=cos1, cos_pc2=abs(V[0][:, 1] @ V[1][:, 1]), sub_min=sv.min(), sub_mean=sv.mean())
    return out


def scale_issue(D, j=500, factor=100.0):
    X = D["X"][:, :]
    Xs = X.copy(); Xs[:, j] *= factor                     # 一个特征换了单位（比如元 → 分）
    res = {}
    for name, M in (("原始单位", X), (f"第 {j} 个特征乘以 {factor:.0f}", Xs), ("先标准化", (Xs - Xs.mean(0)) / Xs.std(0))):
        Mc = M - M.mean(0)
        _, s, Vt = np.linalg.svd(Mc, full_matrices=False)
        res[name] = dict(load=abs(Vt[0, j]), share=s[0] ** 2 / (s ** 2).sum())
    return res


# ---------- 高频：Ridge 还是 Lasso ----------

SCENARIOS = {
    "dense": ("稠密：200 个弱信号，相关 0.3", 0.3),
    "versions": ("同一批信号的 10 个回看窗口版本，相关 0.9", 0.9),
    "sparse": ("稀疏：200 个里只有 5 个有用，相关 0.3", 0.3),
}


def hft_data(rng, n, scenario, p=200, block=10):
    """200 个特征分成 20 块，块内相关 rho（同一类盘口特征的不同版本）。"""
    X = make_x(rng, n, p, block, SCENARIOS[scenario][1])
    beta = np.zeros(p)
    if scenario == "dense":
        beta[:] = 0.012                                    # 每个特征都有一点用
    elif scenario == "versions":
        beta[:100] = 0.012                                 # 前 10 块：信号分散在 10 个高度相关的版本上
    else:
        beta[[0, 30, 60, 90, 120]] = 0.12                  # 只有 5 个特征有用
    return X, X @ beta + rng.standard_normal(n), beta


def hft_stability(scenario, seed=0, windows=12, n_win=2000, p=200):
    rng = np.random.default_rng(seed)
    X, y, beta = hft_data(rng, windows * n_win, scenario, p)
    Xte, yte, _ = hft_data(rng, 20000, scenario, p)
    # 第 0 个窗口里用前一半训练、后一半验证选超参数
    a, b = slice(0, n_win // 2), slice(n_win // 2, n_win)
    lams = np.logspace(0, 4, 30)
    lam = lams[int(np.argmax([r2(y[b], c + X[b] @ w) for c, w in ridge_svd(X[a], y[a], lams)]))]
    al_grid = np.logspace(-3.5, -1, 25)
    al = al_grid[int(np.argmax([r2(y[b], Lasso(alpha=g).fit(X[a], y[a]).predict(X[b])) for g in al_grid]))]
    en_grid = al_grid * 2
    en = en_grid[int(np.argmax([r2(y[b], ElasticNet(alpha=g, l1_ratio=0.5).fit(X[a], y[a]).predict(X[b])) for g in en_grid]))]
    models = {
        "Ridge": lambda Xw, yw: (lambda f: f)(ridge_svd(Xw, yw, [lam])[0]),
        "Lasso": lambda Xw, yw: (lambda m: (m.intercept_, m.coef_))(Lasso(alpha=al).fit(Xw, yw)),
        "Elastic Net": lambda Xw, yw: (lambda m: (m.intercept_, m.coef_))(ElasticNet(alpha=en, l1_ratio=0.5).fit(Xw, yw)),
    }
    res = {}
    for name, fit in models.items():
        B, R2, T = [], [], []
        for w in range(windows):
            sl = slice(w * n_win, (w + 1) * n_win)
            t0 = time.perf_counter(); c, coef = fit(X[sl], y[sl]); T.append(time.perf_counter() - t0)
            B.append(coef); R2.append(r2(yte, c + Xte @ coef))
        B = np.array(B)
        nz = np.abs(B) > 1e-10
        jac = [(nz[i] & nz[i + 1]).sum() / max((nz[i] | nz[i + 1]).sum(), 1) for i in range(windows - 1)]
        turn = [np.abs(B[i + 1] - B[i]).sum() / np.abs(B[i]).sum() for i in range(windows - 1)]
        P1 = Xte[:2000] @ B.T                              # 同一批行情上各窗口模型的预测
        pc = np.mean([np.corrcoef(P1[:, i], P1[:, i + 1])[0, 1] for i in range(windows - 1)])
        res[name] = dict(r2=np.mean(R2), nnz=nz.sum(1).mean(), jaccard=np.mean(jac), turnover=np.mean(turn),
                         pred_corr=pc, fit_ms=1e3 * np.mean(T), B=B)
    res["_params"] = dict(lam=lam, alpha=al, en=en, true_r2=r2(yte, Xte @ beta))
    return res


# ---------- 计算量 ----------

def timing(D):
    X, y = D["X"], D["y"]
    out = {}
    t0 = time.perf_counter(); univariate(X, y); out["1000 个单变量回归（Xᵀy）"] = time.perf_counter() - t0
    t0 = time.perf_counter(); Xc = X - X.mean(0); G = Xc.T @ Xc; out["XᵀX（多元回归的充分统计量）"] = time.perf_counter() - t0
    t0 = time.perf_counter(); np.linalg.solve(G, Xc.T @ (y - y.mean())); out["解 1000 维方程组"] = time.perf_counter() - t0
    t0 = time.perf_counter(); np.linalg.svd(Xc, full_matrices=False); out["SVD（PCA / Ridge 路径）"] = time.perf_counter() - t0
    t0 = time.perf_counter(); lasso_path(Xc, y - y.mean(), alphas=40, eps=1e-3); out["Lasso 路径（40 个 α）"] = time.perf_counter() - t0
    return out


# ---------- 拓展 ----------

def scaling(ps=(250, 500, 1000, 2000), n=6000, seed=0, reps=3):
    """拓展 1：同样 n 行，p 变大时，单变量一遍（Σx、Σx²、Σxy）和累加 XᵀX 的时间。
    返回 [(p, 单变量秒数, XᵀX 秒数, 时间比, 运算次数比 p/6)]。"""
    rng = np.random.default_rng(seed)
    out = []
    for p in ps:
        X = rng.standard_normal((n, p)); y = rng.standard_normal(n)
        t0 = time.perf_counter()
        for _ in range(reps):
            X.sum(0); (X * X).sum(0); X.T @ y
        t1 = (time.perf_counter() - t0) / reps
        t0 = time.perf_counter()
        for _ in range(reps):
            X.T @ X
        t2 = (time.perf_counter() - t0) / reps
        out.append((p, t1, t2, t2 / t1, p / 6))
    return out


def selection_bias(D, k=50):
    """拓展 2：按训练数据的 |t| 选前 k 个变量；同一批变量在“现在”的 20000 行上重新算斜率。
    按类型分组，返回 {类型: (个数, 训练斜率绝对值的均值, 新数据上同号斜率的均值)}。"""
    u = univariate(D["X"], D["y"])
    v = univariate(D["Xte"], D["yte"])
    top = np.argsort(-np.abs(u["t"]))[:k]
    act = np.flatnonzero(D["beta"])
    blocks = set((act // 10).tolist())
    kinds = {}
    for j in top:
        if j in act:
            g = "真正有用"
        elif j == 160:
            g = "只在前 3 年有用"
        elif j // 10 in blocks:
            g = "无用，但和有用变量同块"
        else:
            g = "无用"
        kinds.setdefault(g, []).append(j)
    out = {}
    for g, js in kinds.items():
        js = np.array(js)
        sgn = np.sign(u["slope"][js])
        out[g] = (len(js), float(np.abs(u["slope"][js]).mean()), float((sgn * v["slope"][js]).mean()))
    return out
