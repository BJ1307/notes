"""第 98 题：过拟合和怎么防；时间序列的回测（走步验证、清洗和禁区、前视偏差、多重检验、交易成本）。"""
from math import erf, exp, log, sqrt

import numpy as np
from scipy import stats
from sklearn.neighbors import KNeighborsRegressor

# ---------- 1. 复杂度和过拟合：多项式 ----------


def poly_data(rng, n, noise=0.3):
    x = rng.uniform(-1, 1, n)
    return x, np.sin(np.pi * x) + noise * rng.standard_normal(n)


def poly_curve(degrees=range(0, 16), n_train=30, n_test=2000, reps=200, seed=0):
    rng = np.random.default_rng(seed)
    tr, te = np.zeros(len(degrees)), np.zeros(len(degrees))
    xt, yt = poly_data(rng, n_test)
    for _ in range(reps):
        x, y = poly_data(rng, n_train)
        for i, d in enumerate(degrees):
            V = np.polynomial.legendre.legvander(x, d)      # 勒让德基：比 1, x, x² … 数值稳定
            c = np.linalg.lstsq(V, y, rcond=None)[0]
            tr[i] += np.mean((V @ c - y) ** 2)
            te[i] += np.mean((np.polynomial.legendre.legvander(xt, d) @ c - yt) ** 2)
    return list(degrees), tr / reps, te / reps


# ---------- 2. 时间序列交叉验证：随机 K 折会泄漏 ----------


def leaky_data(seed=1, n=5000, h=20, k=5, phi=0.98):
    """特征是慢变的 AR(1)，目标是未来 h 期收益之和（相邻目标重叠），而且和特征完全无关。"""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, k))
    for t in range(1, n):
        X[t] = phi * X[t - 1] + rng.standard_normal(k) * sqrt(1 - phi ** 2)
    r = rng.standard_normal(n + h)
    y = np.array([r[t + 1:t + 1 + h].sum() for t in range(n)])
    return X, y


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def cv_scores(X, y, h=20, folds=5, embargo=20, seed=0, model=lambda: KNeighborsRegressor(10)):
    n = len(y)
    rng = np.random.default_rng(seed)
    out = {}
    # (a) 随机打乱的 K 折
    perm = rng.permutation(n)
    pred = np.zeros(n)
    for f in range(folds):
        te = perm[f::folds]
        tr = np.setdiff1d(perm, te)
        pred[te] = model().fit(X[tr], y[tr]).predict(X[te])
    out["随机打乱的 K 折"] = r2(y, pred)
    # (b) 按时间分块的 K 折，不清洗
    blocks = np.array_split(np.arange(n), folds)
    pred = np.zeros(n)
    for te in blocks:
        tr = np.setdiff1d(np.arange(n), te)
        pred[te] = model().fit(X[tr], y[tr]).predict(X[te])
    out["按时间分块的 K 折（不清洗）"] = r2(y, pred)
    # (c) 分块 + 清洗 + 禁区
    pred = np.zeros(n)
    for te in blocks:
        a, b = te[0], te[-1] + 1
        keep = (np.arange(n) < a - h) | (np.arange(n) >= b + embargo)   # 删掉目标和测试期重叠的、以及紧跟测试期的
        tr = np.arange(n)[keep]
        pred[te] = model().fit(X[tr], y[tr]).predict(X[te])
    out["分块 + 清洗 + 禁区"] = r2(y, pred)
    # (d) 走步：只用过去，训练期末尾和测试期之间隔开 h
    preds, ys = [], []
    for te in blocks:
        a = te[0]
        if a - h < max(50, n // 10):                         # 历史太短的块不测
            continue
        tr = np.arange(0, a - h)
        preds.append(model().fit(X[tr], y[tr]).predict(X[te])); ys.append(y[te])
    out["走步验证（只用过去，隔开 h）"] = r2(np.concatenate(ys), np.concatenate(preds))
    return out


# ---------- 3. 选择造成的过拟合：试了 N 个策略 ----------


def expected_max_normal(N):
    """N 个独立标准正态的最大值的期望（Bailey–López de Prado 的近似）。"""
    if N == 1:
        return 0.0
    g = 0.5772156649
    return (1 - g) * stats.norm.ppf(1 - 1 / N) + g * stats.norm.ppf(1 - 1 / (N * np.e))


def selection_bias(Ns=(1, 10, 100, 1000, 10000), T=252 * 2, reps=200, seed=2):
    """每个策略的日收益都是纯噪声（真实夏普 0）。挑样本内夏普最高的，看它样本外的表现。"""
    rng = np.random.default_rng(seed)
    rows = []
    for N in Ns:
        best_is, best_oos = [], []
        for _ in range(reps if N <= 1000 else reps // 4):
            R = rng.standard_normal((N, 2 * T)) * 0.01
            sr_is = R[:, :T].mean(1) / R[:, :T].std(1) * sqrt(252)
            j = int(np.argmax(sr_is))
            best_is.append(sr_is[j])
            best_oos.append(R[j, T:].mean() / R[j, T:].std() * sqrt(252))
        rows.append((N, np.mean(best_is), expected_max_normal(N) * sqrt(252 / T), np.mean(best_oos)))
    return rows


def deflated_sharpe(sr_annual, T_days, N, skew=0.0, kurt=3.0, sr_var_annual=None):
    """Bailey & López de Prado (2014) 的通缩夏普：考虑了试了 N 次以后，观测到的夏普显著的概率。"""
    sr = sr_annual / sqrt(252)                               # 换成日频
    v = (sr_var_annual if sr_var_annual is not None else 1.0 / (T_days / 252)) / 252
    sr0 = sqrt(v) * expected_max_normal(N)                    # 纯运气时“最好的那个”的期望夏普
    z = (sr - sr0) * sqrt(T_days - 1) / sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return sr0 * sqrt(252), float(stats.norm.cdf(z))


# ---------- 4. 前视偏差 ----------


def lookahead_demos(seed=3, T=2000, p=500, k=10, window=500):
    rng = np.random.default_rng(seed)
    out = {}
    r = rng.standard_normal(T) * 0.01
    sig = np.sign(r)
    pnl_bug = sig * r                                         # 错位：用 t 时刻的收益决定 t 时刻的仓位
    pnl_ok = sig[:-1] * r[1:]                                 # 正确：t 时刻的信号只能交易 t+1
    sh = lambda x: x.mean() / x.std() * sqrt(252)
    out["信号错位一期（用当天收益交易当天）"] = sh(pnl_bug)
    out["正确对齐"] = sh(pnl_ok)
    # 用全样本挑特征，再做“走步”
    X = rng.standard_normal((T, p)); y = rng.standard_normal(T)
    top = np.argsort(-np.abs(X.T @ (y - y.mean())))[:k]
    pr_bug, pr_ok, ys = [], [], []
    for a in range(window, T, 100):
        tr = slice(a - window, a); te = slice(a, min(a + 100, T))
        b = np.linalg.lstsq(np.c_[np.ones(window), X[tr][:, top]], y[tr], rcond=None)[0]
        pr_bug.append(b[0] + X[te][:, top] @ b[1:])
        sel = np.argsort(-np.abs(X[tr].T @ (y[tr] - y[tr].mean())))[:k]
        b2 = np.linalg.lstsq(np.c_[np.ones(window), X[tr][:, sel]], y[tr], rcond=None)[0]
        pr_ok.append(b2[0] + X[te][:, sel] @ b2[1:]); ys.append(y[te])
    yy = np.concatenate(ys)
    out["R2_bug"] = r2(yy, np.concatenate(pr_bug))
    out["R2_ok"] = r2(yy, np.concatenate(pr_ok))
    out["IC_bug"] = np.corrcoef(yy, np.concatenate(pr_bug))[0, 1]
    out["IC_ok"] = np.corrcoef(yy, np.concatenate(pr_ok))[0, 1]
    return out


# ---------- 5. 回测：交易成本和换手 ----------


def backtest(pos, ret, cost=0.0, ppy=252):
    """pos[t] 是 t 期持有的仓位（用 t−1 之前的信息决定），ret[t] 是 t 期收益。"""
    turnover = np.abs(np.diff(np.r_[0.0, pos]))
    pnl = pos * ret - cost * turnover
    eq = np.r_[0.0, np.cumsum(pnl)]                          # 从 0 开始的累计盈亏
    dd = np.max(np.maximum.accumulate(eq) - eq)
    return dict(sharpe=pnl.mean() / pnl.std() * sqrt(ppy), mean=pnl.mean(), turnover=turnover.mean(), maxdd=dd,
                hit=float(np.mean(pnl[pos != 0] > 0)), pnl=pnl)


def cost_experiment(seed=4, T=40000, phi=0.9, beta=0.01, costs=(0.0, 0.002, 0.005, 0.01, 0.02)):
    """信号 s 是 AR(1)，下一期收益 r = β·s + 噪声。比较“直接按信号”和“平滑后的信号”。"""
    rng = np.random.default_rng(seed)
    s = np.zeros(T)
    for t in range(1, T):
        s[t] = phi * s[t - 1] + sqrt(1 - phi ** 2) * rng.standard_normal()
    r = np.r_[0.0, beta * s[:-1] + rng.standard_normal(T - 1)]
    pos_raw = np.r_[0.0, np.sign(s[:-1])]
    pos_smooth = np.r_[0.0, np.clip(s[:-1], -1, 1)]
    ema = np.zeros(T)
    for t in range(1, T):
        ema[t] = 0.7 * ema[t - 1] + 0.3 * s[t]
    pos_ema = np.r_[0.0, np.clip(ema[:-1] / ema.std(), -1, 1)]
    rows = []
    for c in costs:
        rows.append((c, *(backtest(p, r, c, 252 * 390)["sharpe"] for p in (pos_raw, pos_smooth, pos_ema))))
    turn = [backtest(p, r)["turnover"] for p in (pos_raw, pos_smooth, pos_ema)]
    return rows, turn, dict(s=s, r=r)


# ---------- 拓展 ----------

def bonferroni_thresholds(Ns=(1, 10, 100, 1000), reps=20000, seed=11):
    """拓展 1：N 个独立的纯噪声 t 值。“最大的 |t| 超过 1.96”的概率（理论 1 − 0.95^N 和模拟），
    以及 Bonferroni 门槛 Φ⁻¹(1 − 0.025/N) 和超过它的模拟概率。"""
    rng = np.random.default_rng(seed)
    out = []
    for N in Ns:
        m = np.abs(rng.standard_normal((reps, N))).max(1)
        thr = stats.norm.ppf(1 - 0.025 / N)
        out.append((N, 1 - 0.95 ** N, float(np.mean(m > 1.96)), thr, float(np.mean(m > thr))))
    return out


def sharpe_length(srs=(0.5, 1.0, 2.0), years=(1, 3, 10), reps=4000, seed=12, ppy=252):
    """拓展 2：真实年化夏普 sr、回测 years 年（日收益正态）。年化夏普估计的标准差（模拟和公式 sqrt((1 + SR_d²/2)·ppy/T)），
    以及单侧 5% 检验“夏普 > 0”的通过率（检验力）。"""
    rng = np.random.default_rng(seed)
    out = []
    for sr in srs:
        mu = sr / sqrt(ppy)
        for y in years:
            T = int(y * ppy)
            R = mu + rng.standard_normal((reps, T))
            est = R.mean(1) / R.std(1) * sqrt(ppy)
            se_formula = sqrt((1 + mu ** 2 / 2) * ppy / T)
            out.append((sr, y, float(est.std()), se_formula, float(np.mean(est / se_formula > 1.645))))
    return out
