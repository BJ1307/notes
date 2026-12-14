"""高相关自变量的回归：诊断共线性、Lasso 选变量、用选出的变量重新拟合、选择的稳定性、选择后推断的偏差。只用来核对页面。"""
import math
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import ElasticNetCV, Lasso, LassoCV, LinearRegression, RidgeCV, lasso_path
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

GROUPS = {"A": ["x1", "x2", "x3"], "B": ["x4", "x5", "x6"], "C": ["x7", "x8", "x9"], "独立": ["x10", "x11", "x12"]}
RHO = {"A": 0.95, "B": 0.9, "C": 0.9}
BETA = {"x1": 1.0, "x4": -0.8, "x10": 0.6}
COLS = [f"x{j}" for j in range(1, 13)]


def make_X(n, rng):
    """三组、每组三列，组内相关系数约为 RHO；再加三列独立的。每列方差 1。"""
    out = {}
    for g, cols in GROUPS.items():
        if g in RHO:
            z = rng.normal(0, 1, n)
            for c in cols:
                out[c] = math.sqrt(RHO[g]) * z + math.sqrt(1 - RHO[g]) * rng.normal(0, 1, n)
        else:
            for c in cols:
                out[c] = rng.normal(0, 1, n)
    return pd.DataFrame(out)[COLS]


def make_data(n=150, n_test=2000, sigma=1.0, seed=0, beta=None):
    rng = np.random.default_rng(seed)
    beta = BETA if beta is None else beta
    b = np.array([beta.get(c, 0.0) for c in COLS])
    X, Xt = make_X(n, rng), make_X(n_test, rng)
    y = pd.Series(X.to_numpy() @ b + rng.normal(0, sigma, n), name="y")
    yt = pd.Series(Xt.to_numpy() @ b + rng.normal(0, sigma, n_test), name="y")
    return X, y, Xt, yt, b


def ols_table(X, y):
    """带截距的 OLS：系数、标准误、t、p。"""
    A = np.column_stack([np.ones(len(X)), X.to_numpy()])
    n, p = A.shape
    inv = np.linalg.inv(A.T @ A)
    coef = inv @ A.T @ y.to_numpy()
    e = y.to_numpy() - A @ coef
    s2 = e @ e / (n - p)
    se = np.sqrt(np.diag(inv) * s2)
    t = coef / se
    pv = 2 * stats.t.sf(np.abs(t), n - p)
    return pd.DataFrame({"coef": coef, "se": se, "t": t, "p": pv}, index=["const"] + list(X.columns))


def vif(X):
    """VIF_j = 相关系数矩阵的逆的第 j 个对角元。"""
    R = np.corrcoef(X.to_numpy(), rowvar=False)
    return pd.Series(np.diag(np.linalg.inv(R)), index=X.columns)


def cond_number(X):
    Z = StandardScaler().fit_transform(X)
    s = np.linalg.svd(Z, compute_uv=False)
    return s[0] / s[-1]


def lasso_cv(X, y, seed=0):
    sc = StandardScaler().fit(X)
    cv = LassoCV(cv=KFold(5, shuffle=True, random_state=seed), alphas=100).fit(sc.transform(X), y)
    return cv, sc


def one_se_alpha(cv):
    """1-SE 规则：交叉验证误差不超过“最小值 + 一个标准误”的最大 alpha。"""
    m = cv.mse_path_.mean(1)
    se = cv.mse_path_.std(1, ddof=1) / math.sqrt(cv.mse_path_.shape[1])
    k = np.argmin(m)
    ok = np.where(m <= m[k] + se[k])[0]
    return cv.alphas_[ok].max()


def path(X, y):
    Z = StandardScaler().fit_transform(X)
    alphas, coefs, _ = lasso_path(Z, y - y.mean(), alphas=100)
    return alphas, coefs


def selected(X, y, alpha=None, seed=0):
    cv, sc = lasso_cv(X, y, seed)
    a = cv.alpha_ if alpha is None else alpha
    m = Lasso(alpha=a).fit(sc.transform(X), y)
    return [c for c, b in zip(X.columns, m.coef_) if b != 0], m, sc


def r2(y, pred):
    y = np.asarray(y)
    return 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)


def fit_methods(X, y, Xt, yt, seed=0):
    """各方法在测试集上的 R²、选了几个变量。"""
    out = {}
    sc = StandardScaler().fit(X)
    Z, Zt = sc.transform(X), sc.transform(Xt)
    ols = LinearRegression().fit(Z, y)
    out["全部变量 OLS"] = (r2(yt, ols.predict(Zt)), X.shape[1])
    rid = RidgeCV(alphas=np.logspace(-3, 3, 50)).fit(Z, y)
    out["岭回归（CV）"] = (r2(yt, rid.predict(Zt)), X.shape[1])
    cv = LassoCV(cv=KFold(5, shuffle=True, random_state=seed), alphas=100).fit(Z, y)
    sel = [c for c, b in zip(X.columns, cv.coef_) if b != 0]
    out["Lasso（CV 最小）"] = (r2(yt, cv.predict(Zt)), len(sel))
    if sel:
        ref = LinearRegression().fit(X[sel], y)
        out["Lasso 选 + OLS 重拟合"] = (r2(yt, ref.predict(Xt[sel])), len(sel))
    else:
        out["Lasso 选 + OLS 重拟合"] = (r2(yt, np.full(len(yt), y.mean())), 0)
    a1 = one_se_alpha(cv)
    m1 = Lasso(alpha=a1).fit(Z, y)
    sel1 = [c for c, b in zip(X.columns, m1.coef_) if b != 0]
    if sel1:
        ref1 = LinearRegression().fit(X[sel1], y)
        out["Lasso（1-SE）选 + OLS 重拟合"] = (r2(yt, ref1.predict(Xt[sel1])), len(sel1))
    else:
        out["Lasso（1-SE）选 + OLS 重拟合"] = (r2(yt, np.full(len(yt), y.mean())), 0)
    en = ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8], cv=KFold(5, shuffle=True, random_state=seed), alphas=60).fit(Z, y)
    out["Elastic Net（CV）"] = (r2(yt, en.predict(Zt)), int(np.sum(en.coef_ != 0)))
    true = [c for c in X.columns if c in BETA]
    orc = LinearRegression().fit(X[true], y)
    out["真实变量 OLS（做不到的基准）"] = (r2(yt, orc.predict(Xt[true])), len(true))
    return out


def compare(reps=40, n=150, seed0=100):
    """多份数据平均：每种方法测试集 R² 的平均和平均选了几个变量。"""
    acc = {}
    for r in range(reps):
        X, y, Xt, yt, _ = make_data(n=n, seed=seed0 + r, n_test=1000)
        for k, (v, m) in fit_methods(X, y, Xt, yt, seed=r).items():
            acc.setdefault(k, []).append((v, m))
    return {k: (np.mean([a for a, _ in v]), np.mean([b for _, b in v])) for k, v in acc.items()}


def bootstrap_freq(X, y, B=100, seed=0, alpha=None):
    """有放回地重抽样本 B 次，每次用同一个 alpha 跑 Lasso，统计每个变量被选中的比例。"""
    rng = np.random.default_rng(seed)
    if alpha is None:
        cv, _ = lasso_cv(X, y)
        alpha = cv.alpha_
    cnt = pd.Series(0.0, index=X.columns)
    for _ in range(B):
        idx = rng.integers(0, len(X), len(X))
        Xb, yb = X.iloc[idx], y.iloc[idx]
        m = Lasso(alpha=alpha).fit(StandardScaler().fit_transform(Xb), yb)
        cnt += (m.coef_ != 0)
    return cnt / B


def post_selection_null(reps=300, n=150, seed=0):
    """所有真系数都是 0：用 Lasso（CV）选，再在同一份数据上 OLS 重拟合，被选中变量的 p 值；对比样本拆分（前一半选、后一半拟合）。"""
    zero = {}
    p_same, p_split, n_any = [], [], 0
    for r in range(reps):
        X, y, _, _, _ = make_data(n=n, seed=seed + r, beta=zero, n_test=10)
        sel, _, _ = selected(X, y, seed=r)
        if sel:
            n_any += 1
            p_same += list(ols_table(X[sel], y)["p"].iloc[1:])
        h = n // 2
        sel_a, _, _ = selected(X.iloc[:h], y.iloc[:h], seed=r)
        if sel_a:
            p_split += list(ols_table(X.iloc[h:][sel_a].reset_index(drop=True), y.iloc[h:].reset_index(drop=True))["p"].iloc[1:])
    return np.array(p_same), np.array(p_split), n_any / reps
