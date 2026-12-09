"""建模用到的模型和验证方法。

- 前 4 天开发：每次留出一天验证（leave-one-day-out，LODO），用来挑参数和比较模型；
- 第 5 天（6 月 14 日）只在最后测一次；
- 训练时把目标截断在 ±3 tick 内，评估时用原始目标；
- 评估指标 IC = 预测值和真实值的相关系数。
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from data import DEV, TEST

warnings.filterwarnings("ignore")
clip = lambda y: np.clip(y, -3, 3)
ic = lambda a, b: float(np.corrcoef(a, b)[0, 1])
slog = lambda x: np.sign(x) * np.log1p(np.abs(x))      # 带符号的对数，压住厚尾

# ---------------- 每秒网格（EDA 和其他题目的对比实验用） ----------------
META = ["day", "t"]
TARGETS = ["y1", "y2", "y3", "y5", "y10", "y30", "y_smooth", "next_dir", "half_spread"]
EXTRA = ["race_5s", "race_30s", "imb1_dm", "norders_dm"]
INTER_SRC = ["imb1", "norders_imb", "imb_depth", "last_move_dir", "dmid_5s", "rem_back_5s", "add_inside_5s"]


def base_features(G):
    return [c for c in G.columns if c not in META + TARGETS + EXTRA]


def flow_features(cols):
    return [c for c in cols if any(c.startswith(p) for p in ["add_", "rem_", "depleted_", "ofi_"])]


def prep(df, extra=(), inter=True):
    """基础特征 + 可选的额外特征；流量特征取带符号对数；可选地加上"× 价差为 2 tick"的交互项。"""
    base = base_features(df)
    X = df[base + [c for c in extra if c in df]].copy()
    fl = flow_features(base)
    X[fl] = slog(X[fl])
    if inter:
        for c in INTER_SRC:
            X[c + "_xS2"] = X[c] * X["spread2"]
    return X


def lasso(alpha):
    def fit(X, y):
        sc = StandardScaler().fit(X)
        m = Lasso(alpha=alpha, max_iter=10000).fit(sc.transform(X), y)
        f = lambda Z: m.predict(sc.transform(Z))
        f.model, f.scaler, f.cols = m, sc, list(X.columns)
        return f
    return fit


def gbm(min_leaf=1000):
    def fit(X, y):
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=min_leaf,
                                          l2_regularization=1.0, early_stopping=False, random_state=0).fit(X, y)
        return m.predict
    return fit


def ols(X, y):
    return LinearRegression().fit(X, y).predict


def lodo(fit, Xtr_all, trdata, Xte_all=None, tedata=None, y="y5", y_eval=None):
    """留一天交叉验证：返回 (每天的 IC, 每天的预测)。训练和评估的样本集可以不同（比如按事件训练、按秒评估）。"""
    Xte_all = Xtr_all if Xte_all is None else Xte_all
    tedata = trdata if tedata is None else tedata
    y_eval = y_eval or y
    out, preds = [], {}
    for d in DEV:
        tr = (trdata.day.isin(DEV) & (trdata.day != d)).to_numpy(); te = (tedata.day == d).to_numpy()
        p = fit(Xtr_all[tr], clip(trdata.loc[tr, y]))(Xte_all[te])
        preds[d] = p; out.append(ic(p, tedata.loc[te, y_eval]))
    return np.array(out), preds


def fit_test(fit, X, data, y="y5"):
    """用前 4 天训练，在第 5 天上预测。"""
    tr = data.day.isin(DEV).to_numpy(); te = (data.day == TEST).to_numpy()
    f = fit(X[tr], clip(data.loc[tr, y]))
    return f, f(X[te])


def block_boot_diff(p, q, y, B=60, reps=2000, seed=0):
    """按 B 个连续样本切块的配对 bootstrap，返回 IC(p) − IC(q) 的 95% 区间。"""
    rng = np.random.default_rng(seed); n = len(y); nb = n // B
    out = []
    for _ in range(reps):
        idx = (rng.integers(0, nb, nb)[:, None] * B + np.arange(B)).ravel()
        out.append(ic(p[idx], y[idx]) - ic(q[idx], y[idx]))
    return np.percentile(out, [2.5, 97.5])


def zscore(v):
    return (v - v.mean()) / v.std()


# ---------------- Part 2：成交时刻 ----------------
TRADE_FEATS = ["size", "orders_hit", "frac_queue_eaten", "cleared", "moved", "qty_imb", "count_imb", "log_hit_q", "spread2",
               "flow_5s", "flow_30s", "log_gap_prev_trade", "prev_same_dir", "past_move_5s", "past_move_30s",
               "cancel_behind_5s", "cleared_x_size", "spread2_x_count_imb"]


def trade_X(S):
    X = S[TRADE_FEATS].copy()
    for c in ["flow_5s", "flow_30s", "cancel_behind_5s"]:
        X[c] = slog(X[c])
    return X


def l1_logistic(X, y, C=0.05):
    sc = StandardScaler().fit(X)
    m = LogisticRegression(penalty="l1", C=C, solver="liblinear").fit(sc.transform(X), y)
    return lambda Z: m.predict_proba(sc.transform(Z))[:, 1]


__all__ = ["clip", "ic", "slog", "prep", "lasso", "gbm", "ols", "lodo", "fit_test", "block_boot_diff", "zscore",
           "trade_X", "TRADE_FEATS", "l1_logistic", "roc_auc_score", "base_features", "EXTRA"]
