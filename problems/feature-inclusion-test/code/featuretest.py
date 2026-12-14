"""第 95 题：黑箱模型要不要加第 101 个特征；怎么比较两个模型。

数据：100 个旧特征 + 1 个新特征（和第 0 个旧特征相关，相关系数 rho_new），目标
  y = 0.1·Σ_{j<10} x_j + 0.2·sin(x_10) + γ·z_new + ε，ε ~ N(0, 1)——信噪比很低。
模型 A 用 100 个特征，模型 B 用 101 个；在训练集上训练，在验证集上比较，在“未见数据”（很大的测试集）上看真实结果。

  make_data(seed, n, gamma, rho_new)    生成 (X_old, z_new, y)
  fit_predict(kind, Xtr, ytr, Xev, seed)  "ridge"（快，用于大量重复）或 "hgb"（梯度提升树，真正的黑箱）
  paired(eA2, eB2, lag)                 配对比较：d_i = e_B² − e_A²，均值、标准差、标准误、t、单侧 p；lag > 0 时用 Newey–West
  naive(eA2, eB2)                       “比较两个数”：分别算两个 MSE 的标准误，当成独立的两个数相减
  bootstrap(eA2, eB2, reps, seed, block) 配对自助法：同时重抽两个模型的误差，得到 MSE_A、MSE_B、差的分布
  sign_flip(d, reps, seed)              随机翻转 d 的符号，得到置换检验的 p 值
  decide(d, c, alpha, lag)              决策规则：改进量的单侧置信上界 < −c 才加入
  calibrate(reps, gamma, ...)           重复很多次，看各种规则在“没用”和“有用”两种情况下的表现
  hac_calibration(reps, n, phi)         误差有自相关时，普通 t 检验的第一类错误率 vs Newey–West
  seed_noise(seeds)                     随机训练（不同种子）带来的噪声，同种子（公共随机数）能抵消多少
  permutation_vs_loco(seed, rho_new)    只训练一次的捷径（打乱新特征）和真的重训一次（LOCO）的区别
"""
from math import sqrt

import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge


def make_data(seed, n, gamma=0.08, rho_new=0.5, p=100):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    z = rho_new * X[:, 0] + np.sqrt(1 - rho_new ** 2) * rng.standard_normal(n)
    y = 0.1 * X[:, :10].sum(1) + 0.2 * np.sin(X[:, 10]) + gamma * z + rng.standard_normal(n)
    return X, z, y


def fit_predict(kind, Xtr, ytr, Xev, seed=0):
    if kind == "ridge":
        m = Ridge(alpha=10.0)
    else:
        m = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
                                          max_features=0.5, random_state=seed)
    return m.fit(Xtr, ytr).predict(Xev)


def newey_west_var(d, lag):
    """均值的长期方差 / n：γ0 + 2Σ_{k≤L} (1 − k/(L+1))·γk，再除以 n。"""
    x = d - d.mean()
    n = len(x)
    s = x @ x / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (x[k:] @ x[:-k]) / n
    return s / n


def paired(eA2, eB2, lag=0):
    d = eB2 - eA2
    n = len(d)
    se = sqrt(newey_west_var(d, lag)) if lag > 0 else d.std(ddof=1) / sqrt(n)
    t = d.mean() / se
    return {"d": d, "mean": d.mean(), "sd": d.std(ddof=1), "se": se, "t": t,
            "p_one": stats.norm.cdf(t), "p_two": 2 * stats.norm.sf(abs(t))}


def naive(eA2, eB2):
    n = len(eA2)
    sa, sb = eA2.std(ddof=1) / sqrt(n), eB2.std(ddof=1) / sqrt(n)
    diff = eB2.mean() - eA2.mean()
    se = sqrt(sa * sa + sb * sb)
    return {"mseA": eA2.mean(), "mseB": eB2.mean(), "seA": sa, "seB": sb, "diff": diff, "se": se, "z": diff / se}


def bootstrap(eA2, eB2, reps=2000, seed=0, block=1):
    """配对自助法：每次按相同的下标重抽两个模型的误差（block > 1 时按连续的块重抽，保留时间上的相关）。"""
    rng = np.random.default_rng(seed)
    n = len(eA2)
    out = np.empty((reps, 3))
    nb = int(np.ceil(n / block))
    for r in range(reps):
        if block == 1:
            idx = rng.integers(0, n, n)
        else:
            starts = rng.integers(0, n - block + 1, nb)
            idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        a, b = eA2[idx].mean(), eB2[idx].mean()
        out[r] = (a, b, b - a)
    return out


def sign_flip(d, reps=5000, seed=0):
    """H0：两个模型可以互换，d_i 的正负号是随机的。随机翻转符号，看均值有多少次和观测到的一样负。"""
    rng = np.random.default_rng(seed)
    obs = d.mean()
    signs = rng.choice([-1.0, 1.0], size=(reps, len(d)))
    null = (signs * np.abs(d)).mean(1)
    return float((np.sum(null <= obs) + 1) / (reps + 1))


def decide(d, c=0.0, alpha=0.05, lag=0):
    """加入新特征，当且仅当“B 比 A 的 MSE 低至少 c”在单侧 1 − α 置信水平下成立：mean(d) + z·SE < −c。"""
    n = len(d)
    se = sqrt(newey_west_var(d, lag)) if lag > 0 else d.std(ddof=1) / sqrt(n)
    ub = d.mean() + stats.norm.ppf(1 - alpha) * se
    return ub < -c, ub


def run_once(seed, gamma, n_tr=4000, n_val=4000, n_test=20000, kind="ridge", rho_new=0.5):
    X, z, y = make_data(seed, n_tr + n_val + n_test, gamma, rho_new)
    XB = np.c_[X, z]
    tr, va, te = slice(0, n_tr), slice(n_tr, n_tr + n_val), slice(n_tr + n_val, None)
    pA = fit_predict(kind, X[tr], y[tr], np.r_[X[va], X[te]])
    pB = fit_predict(kind, XB[tr], y[tr], np.r_[XB[va], XB[te]])
    eA2, eB2 = (y[n_tr:] - pA) ** 2, (y[n_tr:] - pB) ** 2
    return eA2[:n_val], eB2[:n_val], eB2[n_val:].mean() - eA2[n_val:].mean()


def calibrate(reps=300, gamma=0.0, n_val=4000, c=0.002):
    """重复 reps 次（每次新数据、重新训练 A 和 B）。返回每条规则“决定加入”的比例，
    以及按规则行事时，未见数据上 MSE 平均下降了多少（不加入记 0）。"""
    names = ["比较两个数：MSE_B < MSE_A 就加", "两个数各自的标准误：差 < −2·SE 才加",
             "配对 t 检验：单侧 p < 5%", f"配对，且改进量的 95% 置信下界 > c = {c}"]
    rows = {k: [] for k in names}
    gains = {k: [] for k in names}
    truth = []
    for r in range(reps):
        eA2, eB2, true_diff = run_once(r, gamma, n_val=n_val)
        nv = naive(eA2, eB2)
        dec = [nv["diff"] < 0, nv["z"] < -2, paired(eA2, eB2)["p_one"] < 0.05, decide(eB2 - eA2, c)[0]]
        for k, v in zip(names, dec):
            rows[k].append(v)
            gains[k].append(-true_diff if v else 0.0)        # 未见数据上 MSE 的真实下降
        truth.append(-true_diff)
    return {k: (float(np.mean(rows[k])), float(np.mean(gains[k]))) for k in names}, float(np.mean(truth))


def hac_calibration(reps=2000, n=4000, phi=0.6, lag=20, seed=1):
    """H0 成立（d 的均值为 0），但 d 有 AR(1) 自相关（例如重叠的收益目标）。看 5% 双侧检验的拒绝率。"""
    rng = np.random.default_rng(seed)
    rej_iid = rej_nw = 0
    for _ in range(reps):
        e = rng.standard_normal(n)
        d = np.empty(n)
        d[0] = e[0]
        for i in range(1, n):
            d[i] = phi * d[i - 1] + e[i]
        rej_iid += abs(d.mean() / (d.std(ddof=1) / sqrt(n))) > 1.96
        rej_nw += abs(d.mean() / sqrt(newey_west_var(d, lag))) > 1.96
    return rej_iid / reps, rej_nw / reps


def seed_noise(seeds=(0, 1, 2, 3, 4), data_seed=7, gamma=0.08):
    X, z, y = make_data(data_seed, 4000 + 4000 + 20000, gamma)
    XB = np.c_[X, z]
    tr, va = slice(0, 4000), slice(4000, 8000)
    pA = {s: fit_predict("hgb", X[tr], y[tr], X[va], s) for s in seeds}
    pB = {s: fit_predict("hgb", XB[tr], y[tr], XB[va], s) for s in seeds}
    yv = y[va]
    rows = []
    for s in seeds:
        rows.append((s, np.mean((yv - pA[s]) ** 2), np.mean((yv - pB[s]) ** 2)))
    same = [b - a for _, a, b in rows]
    cross = [np.mean((yv - pB[s2]) ** 2) - np.mean((yv - pA[s1]) ** 2) for s1 in seeds for s2 in seeds if s1 != s2]
    avgA = np.mean([pA[s] for s in seeds], 0)
    avgB = np.mean([pB[s] for s in seeds], 0)
    return rows, np.std(same, ddof=1), np.std(cross, ddof=1), paired((yv - avgA) ** 2, (yv - avgB) ** 2)


def permutation_vs_loco(seed=3, rho_new=0.8, gamma=0.08, n=4000):
    """一次训练的捷径：只训练 B，在验证集上把新特征打乱，看 MSE 涨多少（置换重要性）。
    和真正重训一个不含新特征的 A（LOCO）比较。新特征和旧特征高度相关时，两者差别很大。"""
    X, z, y = make_data(seed, 2 * n + 20000, gamma, rho_new)
    XB = np.c_[X, z]
    tr, va = slice(0, n), slice(n, 2 * n)
    mB = Ridge(alpha=10.0).fit(XB[tr], y[tr])
    mA = Ridge(alpha=10.0).fit(X[tr], y[tr])
    yv = y[va]
    eB = (yv - mB.predict(XB[va])) ** 2
    eA = (yv - mA.predict(X[va])) ** 2
    rng = np.random.default_rng(seed)
    Xp = XB[va].copy()
    Xp[:, -1] = rng.permutation(Xp[:, -1])
    ePerm = (yv - mB.predict(Xp)) ** 2
    Xm = XB[va].copy()
    Xm[:, -1] = z[tr].mean()
    eMean = (yv - mB.predict(Xm)) ** 2
    return {"LOCO：重训不含新特征的 A，MSE_A − MSE_B": eA.mean() - eB.mean(),
            "打乱新特征，MSE 上升": ePerm.mean() - eB.mean(),
            "把新特征换成训练均值，MSE 上升": eMean.mean() - eB.mean(),
            "B 里新特征的系数": mB.coef_[-1], "B 里第 0 个旧特征的系数": mB.coef_[0], "A 里第 0 个旧特征的系数": mA.coef_[0]}


def importance_shortcuts(seeds=(3, 4, 5, 6, 7), rho_new=0.8, gamma=0.08, n=4000, n_val=20000):
    """拓展：只训练一次的几种捷径和 LOCO 的比较。验证集取大一些（20000）、对几个数据种子取平均，压低抽样噪声。
    条件置换：在模拟里知道 z | x0 的条件分布，就从里面重新抽 z（z' = ρ·x0 + sqrt(1 − ρ²)·ε'）。"""
    out = {"LOCO": [], "置换": [], "条件置换": [], "换成均值": []}
    for seed in seeds:
        X, z, y = make_data(seed, n + n_val, gamma, rho_new)
        XB = np.c_[X, z]
        tr, va = slice(0, n), slice(n, None)
        mB = Ridge(alpha=10.0).fit(XB[tr], y[tr])
        mA = Ridge(alpha=10.0).fit(X[tr], y[tr])
        yv = y[va]
        eB = np.mean((yv - mB.predict(XB[va])) ** 2)
        rng = np.random.default_rng(seed + 100)
        out["LOCO"].append(np.mean((yv - mA.predict(X[va])) ** 2) - eB)
        for name, newz in [("置换", rng.permutation(z[va])),
                           ("条件置换", rho_new * X[va, 0] + np.sqrt(1 - rho_new ** 2) * rng.standard_normal(n_val)),
                           ("换成均值", np.full(n_val, z[tr].mean()))]:
            Xp = XB[va].copy()
            Xp[:, -1] = newz
            out[name].append(np.mean((yv - mB.predict(Xp)) ** 2) - eB)
    return {k: float(np.mean(v)) for k, v in out.items()}


def multi_candidates(reps=100, m=20, n_tr=4000, n_val=4000, alpha=0.05, seed0=500):
    """拓展：有 m 个都没用的候选特征，各自和基准 A 做配对检验。
    返回：“挑 p 最小的那个，p < α 就加”的误加率、Bonferroni（p < α/m）的误加率、单个候选 p < α 的比例。"""
    naive_add = bonf_add = single = 0
    for r in range(reps):
        rng = np.random.default_rng(seed0 + r)
        X, _, y = make_data(seed0 + r, n_tr + n_val, 0.0)
        Z = rng.standard_normal((n_tr + n_val, m))
        tr, va = slice(0, n_tr), slice(n_tr, None)
        eA = (y[va] - Ridge(alpha=10.0).fit(X[tr], y[tr]).predict(X[va])) ** 2
        ps_ = []
        for j in range(m):
            XB = np.c_[X, Z[:, j]]
            eB = (y[va] - Ridge(alpha=10.0).fit(XB[tr], y[tr]).predict(XB[va])) ** 2
            ps_.append(paired(eA, eB)["p_one"])
        naive_add += min(ps_) < alpha
        bonf_add += min(ps_) < alpha / m
        single += sum(p_ < alpha for p_ in ps_)
    return naive_add / reps, bonf_add / reps, single / (reps * m)


if __name__ == "__main__":
    import time
    t = time.time()
    eA2, eB2, td = run_once(0, 0.08)
    print(paired(eA2, eB2)["mean"], paired(eA2, eB2)["se"], naive(eA2, eB2)["se"], td)
    print(calibrate(60, 0.0), calibrate(60, 0.08))
    print(hac_calibration(300))
    print(time.time() - t)
    r = seed_noise()
    print(r[0], r[1], r[2], r[3]["mean"], r[3]["se"])
    print(permutation_vs_loco())
    print(time.time() - t)
