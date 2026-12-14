"""第 352 题的核对和画图：交叉验证的做法和问题、噪声大时怎么选特征、随机森林和 boosting、岭回归。"""
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, BaggingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


# ---------- 交叉验证本身 ----------

def fold_table(n=10, k=5, seed=0):
    """每个样本被分到哪一折。"""
    f = np.empty(n, int)
    for i, (_, te) in enumerate(KFold(k, shuffle=True, random_state=seed).split(np.arange(n))):
        f[te] = i + 1
    return f


def manual_cv(X, y, k=5, seed=0, model=LinearRegression):
    """手写的 k 折：返回每折的 R^2。"""
    out = []
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(X):
        m = model().fit(X[tr], y[tr])
        out.append(r2(y[te], m.predict(X[te])))
    return np.array(out)


# ---------- 交叉验证的问题 ----------

def leak_selection(n=100, p=2000, top=20, seeds=10):
    """纯噪声数据。先在全部数据上挑出和 y 最相关的 top 个特征再做 CV（泄漏），对比在每一折的训练部分里挑（正确）。"""
    out = []
    for s in range(seeds):
        rng = np.random.default_rng(s)
        X, y = rng.normal(size=(n, p)), rng.normal(size=n)
        c = np.abs((X - X.mean(0)).T @ (y - y.mean()))
        sel = np.argsort(c)[-top:]
        leak = np.mean(manual_cv(X[:, sel], y, seed=s))
        right = []
        for tr, te in KFold(5, shuffle=True, random_state=s).split(X):
            ct = np.abs((X[tr] - X[tr].mean(0)).T @ (y[tr] - y[tr].mean()))
            st = np.argsort(ct)[-top:]
            m = LinearRegression().fit(X[tr][:, st], y[tr])
            right.append(r2(y[te], m.predict(X[te][:, st])))
        out.append((leak, np.mean(right)))
    return np.array(out)


def slow_features(n, k, rng, phi=0.995):
    X = np.zeros((n, k))
    for t in range(1, n):
        X[t] = phi * X[t - 1] + 0.1 * rng.normal(size=k)
    return X


def purged_blocks(n, k, h):
    """按时间分成 k 块；每块做测试时，训练集去掉和测试块相距不到 h 的样本（它们的目标和测试块重叠）。"""
    edges = np.linspace(0, n, k + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        te = np.arange(a, b)
        tr = np.r_[np.arange(0, max(a - h, 0)), np.arange(min(b + h, n), n)]
        yield tr, te


def overlap_leak(n=3000, h=20, seeds=5):
    """目标是未来 h 天收益之和（相邻样本的目标重叠），3 个特征是变化很慢的噪声，和未来收益无关。
    打乱的 KFold 让 kNN 从“时间上的邻居”那里抄到答案；按时间分块并清除边界的 CV 不会。"""
    out = []
    for s in range(seeds):
        rng = np.random.default_rng(100 + s)
        e = rng.normal(size=n + h)
        y = np.convolve(e, np.ones(h), "valid")[1:n + 1]
        X = slow_features(n, 3, rng)
        m = KNeighborsRegressor(5)
        shuf = cross_val_score(m, X, y, cv=KFold(5, shuffle=True, random_state=s), scoring="r2").mean()
        purged = cross_val_score(m, X, y, cv=list(purged_blocks(n, 5, h)), scoring="r2").mean()
        out.append((shuf, purged))
    return np.array(out)


def cv_noise(n=500, rho=0.1, reps=200, seed=0):
    """同一份数据换 200 种随机分折，CV 的 R^2 波动多少；以及不同数据集之间波动多少。"""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = rho * x + np.sqrt(1 - rho ** 2) * rng.normal(size=n)
    same = [manual_cv(x[:, None], y, seed=s).mean() for s in range(reps)]
    diff = []
    for s in range(reps):
        r = np.random.default_rng(1000 + s)
        x2 = r.normal(size=n)
        y2 = rho * x2 + np.sqrt(1 - rho ** 2) * r.normal(size=n)
        diff.append(manual_cv(x2[:, None], y2, seed=0).mean())
    return np.array(same), np.array(diff)


# ---------- 噪声大时选特征 ----------

def per_feature_cv(X, y, k=5, seed=0):
    """每个特征单独做一元回归，k 折里每一折的 R^2。返回 (k, p) 矩阵。"""
    n, p = X.shape
    S = np.empty((k, p))
    for i, (tr, te) in enumerate(KFold(k, shuffle=True, random_state=seed).split(X)):
        xt, yt = X[tr], y[tr]
        b = ((xt - xt.mean(0)) * (yt - yt.mean())[:, None]).sum(0) / ((xt - xt.mean(0)) ** 2).sum(0)
        a = yt.mean() - b * xt.mean(0)
        pred = a + b * X[te]
        yte = y[te]
        S[i] = 1 - ((yte[:, None] - pred) ** 2).sum(0) / ((yte - yte.mean()) ** 2).sum()
    return S


def make_xy(n, p, rho, rng):
    X = rng.normal(size=(n, p))
    y = rho * X[:, 0] + np.sqrt(1 - rho ** 2) * rng.normal(size=n)
    return X, y


def true_r2_univariate(x, y, j, rho):
    """在全部训练数据上拟合特征 j 的一元回归，算它在总体上的 R^2（解析）。
    总体里特征独立、方差 1；y 方差 1；特征 0 和 y 的协方差是 rho。"""
    xj = x[:, j]
    b = np.sum((xj - xj.mean()) * (y - y.mean())) / np.sum((xj - xj.mean()) ** 2)
    a = y.mean() - b * xj.mean()
    c = rho if j == 0 else 0.0
    mse = 1 - 2 * b * c + b ** 2 + a ** 2          # E[(y - a - b x_j)^2]
    return 1 - mse


def perm_null_max(X, y, n_perm=200, seed=0):
    """把 y 打乱 n_perm 次，每次记录所有特征里最好的平均 CV R^2。"""
    rng = np.random.default_rng(seed)
    return np.array([per_feature_cv(X, rng.permutation(y)).mean(0).max() for _ in range(n_perm)])


def nested_estimate(X, y, rho, k=5, seed=0):
    """嵌套 CV：外层每一折里，只用外层训练部分做内层 CV 选特征，再在外层测试部分评价。"""
    scores = []
    for tr, te in KFold(k, shuffle=True, random_state=seed + 7).split(X):
        j = per_feature_cv(X[tr], y[tr], seed=seed).mean(0).argmax()
        m = LinearRegression().fit(X[tr][:, [j]], y[tr])
        scores.append(r2(y[te], m.predict(X[te][:, [j]])))
    return float(np.mean(scores))


def select_sim(n=500, p=50, rho=0.08, sims=300, seed=0, n_perm=0, nested=False):
    """重复模拟：按平均 CV R^2 选第一名。记录是否选中真特征、第一名的 CV 分数、它的真实 R^2、
    以及（可选）置换检验的 p 值和嵌套 CV 的估计。"""
    rng = np.random.default_rng(seed)
    rec = []
    for s in range(sims):
        X, y = make_xy(n, p, rho, rng)
        S = per_feature_cv(X, y, seed=s)
        m = S.mean(0)
        j = int(m.argmax())
        row = dict(true=j == 0, cv=m[j], truth=true_r2_univariate(X, y, j, rho),
                   all_folds_pos=bool((S[:, j] > 0).all()), rank_true=int((m > m[0]).sum()) + 1,
                   se=S[:, j].std(ddof=1) / np.sqrt(S.shape[0]))
        if n_perm:
            null = perm_null_max(X, y, n_perm, seed=s)
            row["pval"] = (1 + np.sum(null >= m[j])) / (1 + n_perm)
        if nested:
            row["nested"] = nested_estimate(X, y, rho, seed=s)
        rec.append(row)
    return rec


def ridge_all_vs_pick(n=500, p=50, rho=0.08, sims=100, seed=1):
    """噪声大时“挑一个特征”与“岭回归用全部特征、λ 由 CV 选”的真实 R^2 对比。"""
    rng = np.random.default_rng(seed)
    out = []
    for s in range(sims):
        X, y = make_xy(n, p, rho, rng)
        j = per_feature_cv(X, y, seed=s).mean(0).argmax()
        pick = true_r2_univariate(X, y, j, rho)
        lams = np.logspace(0, 4, 13)
        cv = [cross_val_score(Ridge(l), X, y, cv=KFold(5, shuffle=True, random_state=s), scoring="r2").mean() for l in lams]
        m = Ridge(lams[int(np.argmax(cv))]).fit(X, y)
        w, a = m.coef_, m.intercept_
        beta = np.zeros(p); beta[0] = rho
        mse = 1 - 2 * w @ beta + w @ w + a ** 2
        out.append((pick, 1 - mse))
    return np.array(out)


# ---------- 树、随机森林、boosting ----------

def tree_data(n=400, seed=0, noise=0.3):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3, 3, size=(n, 5))
    f = np.sin(X[:, 0]) + 0.5 * (X[:, 1] > 0) * X[:, 2]
    return X, f + noise * rng.normal(size=n), f


def stump_example():
    """手算用的 6 个点：一刀切的树桩，再做两轮 boosting。"""
    x = np.array([1.0, 2, 3, 4, 5, 6])
    y = np.array([1.0, 1.2, 0.8, 3.0, 3.2, 2.8])
    best = None
    for s in (x[:-1] + x[1:]) / 2:
        l, r = y[x < s], y[x >= s]
        sse = ((l - l.mean()) ** 2).sum() + ((r - r.mean()) ** 2).sum()
        if best is None or sse < best[1]:
            best = (s, sse, l.mean(), r.mean())
    return x, y, best


def boost_by_hand(x, y, lr=0.5, rounds=3):
    """一刀切的树桩做 boosting，每轮拟合残差。返回每一轮之后的预测。"""
    pred = np.full_like(y, y.mean())
    hist = [pred.copy()]
    for _ in range(rounds):
        res = y - pred
        best = None
        for s in (x[:-1] + x[1:]) / 2:
            l, r = res[x < s], res[x >= s]
            sse = ((l - l.mean()) ** 2).sum() + ((r - r.mean()) ** 2).sum()
            if best is None or sse < best[0]:
                best = (sse, s, l.mean(), r.mean())
        _, s, lv, rv = best
        pred = pred + lr * np.where(x < s, lv, rv)
        hist.append(pred.copy())
    return hist


def model_compare(seed=0):
    X, y, _ = tree_data(seed=seed)
    Xt, yt, ft = tree_data(n=5000, seed=seed + 1)
    models = {
        "一棵不剪枝的树": DecisionTreeRegressor(random_state=0),
        "一棵深度 4 的树": DecisionTreeRegressor(max_depth=4, random_state=0),
        "bagging（200 棵不剪枝的树）": BaggingRegressor(DecisionTreeRegressor(), n_estimators=200, random_state=0),
        "随机森林（200 棵，每次看 3 个特征）": RandomForestRegressor(200, max_features=3, random_state=0),
        "boosting（300 棵深度 3，学习率 0.05）": GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=0),
        "线性回归": LinearRegression(),
    }
    out = {}
    for k, m in models.items():
        m.fit(X, y)
        out[k] = dict(train=r2(y, m.predict(X)), test=r2(yt, m.predict(Xt)))
    out["真实函数（上限）"] = dict(train=np.nan, test=r2(yt, ft))
    return out


def boosting_curves(seed=0):
    X, y, _ = tree_data(seed=seed)
    Xt, yt, _ = tree_data(n=5000, seed=seed + 1)
    curves = {}
    for lr in (0.05, 1.0):
        m = GradientBoostingRegressor(n_estimators=400, max_depth=3, learning_rate=lr, random_state=0).fit(X, y)
        curves[f"boosting 学习率 {lr:g}"] = [r2(yt, p) for p in m.staged_predict(Xt)]
    rf = RandomForestRegressor(400, max_features=3, random_state=0).fit(X, y)
    allp = np.array([t.predict(Xt) for t in rf.estimators_])
    cum = np.cumsum(allp, 0) / np.arange(1, len(allp) + 1)[:, None]
    curves["随机森林"] = [r2(yt, p) for p in cum]
    return curves


# ---------- 岭回归 ----------

def ridge_collinear(n=200, seed=0, lams=np.logspace(-3, 3, 40)):
    """两个高度相关的特征（相关系数 0.99），真实系数都是 1。返回系数路径和每个 λ 下重抽样的系数标准差。"""
    rng = np.random.default_rng(seed)
    path, sd = [], []
    for l in lams:
        coefs = []
        for s in range(100):
            r = np.random.default_rng(10_000 + s)
            z = r.normal(size=n)
            X = np.column_stack([z + 0.1 * r.normal(size=n), z + 0.1 * r.normal(size=n)])
            y = X @ np.array([1.0, 1.0]) + r.normal(size=n)
            coefs.append(Ridge(l).fit(X, y).coef_)
        coefs = np.array(coefs)
        path.append(coefs.mean(0)); sd.append(coefs.std(0))
    return lams, np.array(path), np.array(sd)


def ridge_cv_curve(n=150, p=40, seed=3, lams=np.logspace(-1, 4, 26)):
    """p 接近 n、信号弱时，CV 选 λ 的曲线，以及 1 倍标准误法则选出的 λ。"""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    beta = rng.normal(size=p) * 0.15
    y = X @ beta + rng.normal(size=n)
    M, SE = [], []
    for l in lams:
        s = cross_val_score(Ridge(l), X, y, cv=KFold(10, shuffle=True, random_state=0), scoring="neg_mean_squared_error")
        M.append(-s.mean()); SE.append(s.std(ddof=1) / np.sqrt(len(s)))
    M, SE = np.array(M), np.array(SE)
    i = int(M.argmin())
    j = int(np.max(np.where(M <= M[i] + SE[i])[0]))
    Xt = rng.normal(size=(20000, p)); yt = Xt @ beta + rng.normal(size=20000)
    test = {name: float(np.mean((yt - Ridge(lams[k]).fit(X, y).predict(Xt)) ** 2)) for name, k in (("最小", i), ("1 倍标准误", j))}
    ols = float(np.mean((yt - LinearRegression().fit(X, y).predict(Xt)) ** 2))
    return lams, M, SE, i, j, test, ols
