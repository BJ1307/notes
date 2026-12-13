"""Part 2 详解页用到的分析：为什么用 Lasso、alpha 怎么选、每个处理步骤（trick）各值多少。

都在成交样本表 S 上做；验证方法和 models.py 一致：前 4 天留一天交叉验证（LODO），第 5 天只测一次。
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from data import DEV, TEST
from models import TRADE_FEATS, clip, gbm, ic, lasso, lodo, fit_test, slog, trade_X


def ridge(alpha):
    def fit(X, y):
        sc = StandardScaler().fit(X)
        m = Ridge(alpha=alpha).fit(sc.transform(X), y)
        return lambda Z: m.predict(sc.transform(Z))
    return fit


def ols_all(X, y):
    sc = StandardScaler().fit(X)
    m = LinearRegression().fit(sc.transform(X), y)
    return lambda Z: m.predict(sc.transform(Z))


def univariate_ic(S, X, y="y5"):
    """每个特征单独和目标的相关系数（开发期 4 天合在一起）。"""
    dev = S.day.isin(DEV).to_numpy()
    return pd.Series({c: ic(X.loc[dev, c].to_numpy(), S.loc[dev, y].to_numpy()) for c in X.columns})


def corr_matrix(S, X):
    return X[S.day.isin(DEV).to_numpy()].corr()


def alpha_path(S, X, alphas, y="y5"):
    """开发期 4 天一起训练：每个 alpha 的标准化系数；以及每个 alpha 的 LODO 平均 IC 和非零个数。"""
    dev = S.day.isin(DEV).to_numpy()
    sc = StandardScaler().fit(X[dev]); Z = sc.transform(X[dev]); yy = clip(S.loc[dev, y].to_numpy())
    coefs, ics, nnz = [], [], []
    for a in alphas:
        m = Lasso(alpha=a, max_iter=20000).fit(Z, yy)
        coefs.append(m.coef_); nnz.append(int((m.coef_ != 0).sum()))
        s_, _ = lodo(lasso(a), X, S, y=y)
        ics.append(s_.mean())
    return np.array(coefs), np.array(ics), np.array(nnz)


def model_table(S, X, y="y5"):
    rows = []
    for name, fit in [("普通最小二乘（全部特征）", ols_all), ("岭回归 α = 100", ridge(100.0)),
                      ("Lasso α = 0.001", lasso(0.001)), ("Lasso α = 0.01", lasso(0.01)),
                      ("梯度提升树", gbm(1000))]:
        s_, _ = lodo(fit, X, S, y=y)
        _, p_ = fit_test(fit, X, S, y=y)
        rows.append((name, s_, s_.mean(), ic(p_, S.loc[S.day == TEST, y].to_numpy())))
    return rows


def random_kfold_ic(S, X, fit, y="y5", k=4, seed=0):
    """错误示范：开发期样本随机打乱做 K 折（同一天、相邻时刻的样本会同时出现在训练和验证里）。"""
    dev = S.day.isin(DEV).to_numpy()
    Xd = X[dev].reset_index(drop=True); yd = S.loc[dev, y].reset_index(drop=True)
    out = []
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(Xd):
        p = fit(Xd.iloc[tr], clip(yd.iloc[tr].to_numpy()))(Xd.iloc[te])
        out.append(ic(p, yd.iloc[te].to_numpy()))
    return np.array(out)


def ablations(S, y="y5"):
    """每次去掉一个处理步骤，看 LODO 平均 IC 和测试日 IC 怎么变。"""
    X = trade_X(S)
    res = {}

    def run(name, Xv, yname=y, train_clip=True):
        def fit(Xtr, ytr):
            return lasso(0.001)(Xtr, ytr)
        out = []
        for d in DEV:
            tr = (S.day.isin(DEV) & (S.day != d)).to_numpy(); te = (S.day == d).to_numpy()
            ytr = S.loc[tr, yname].to_numpy()
            p = fit(Xv[tr], clip(ytr) if train_clip else ytr)(Xv[te])
            out.append(ic(p, S.loc[te, yname].to_numpy()))
        tr = S.day.isin(DEV).to_numpy(); te = (S.day == TEST).to_numpy()
        ytr = S.loc[tr, yname].to_numpy()
        p = fit(Xv[tr], clip(ytr) if train_clip else ytr)(Xv[te])
        res[name] = (np.mean(out), ic(p, S.loc[te, yname].to_numpy()))

    run("基准：18 个特征、α = 0.001、所有技巧都用", X)
    run("训练时不截断目标", X, train_clip=False)
    Xr = S[TRADE_FEATS].copy()
    run("流量特征不取带符号对数", Xr)
    run("去掉两个交互项", X.drop(columns=["cleared_x_size", "spread2_x_count_imb"]))
    # 不按成交方向对齐：把和方向有关的特征、目标都换回"买方为正"的原始方向
    s = S.s.to_numpy()[:, None]
    signed_cols = ["moved", "qty_imb", "count_imb", "flow_5s", "flow_30s", "prev_same_dir", "past_move_5s",
                   "past_move_30s", "cancel_behind_5s", "spread2_x_count_imb"]
    Xu = X.copy(); Xu[signed_cols] = Xu[signed_cols].to_numpy() * s
    Xu["s"] = S.s.to_numpy()
    S_raw = S.assign(y_raw=S[y] * S.s)
    tmp = {}
    out = []
    for d in DEV:
        tr = (S.day.isin(DEV) & (S.day != d)).to_numpy(); te = (S.day == d).to_numpy()
        p = lasso(0.001)(Xu[tr], clip(S_raw.loc[tr, "y_raw"].to_numpy()))(Xu[te])
        out.append(ic(p * S.s.to_numpy()[te], S.loc[te, y].to_numpy()))
    tr = S.day.isin(DEV).to_numpy(); te = (S.day == TEST).to_numpy()
    p = lasso(0.001)(Xu[tr], clip(S_raw.loc[tr, "y_raw"].to_numpy()))(Xu[te])
    res["不按成交方向对齐（买卖各用原始符号）"] = (np.mean(out), ic(p * S.s.to_numpy()[te], S.loc[te, y].to_numpy()))
    return res


GROUPS = {
    "这笔成交本身": ["size", "orders_hit", "frac_queue_eaten", "cleared", "moved"],
    "成交后的队伍": ["qty_imb", "count_imb", "log_hit_q", "spread2"],
    "之前的历史": ["flow_5s", "flow_30s", "log_gap_prev_trade", "prev_same_dir", "past_move_5s", "past_move_30s",
               "cancel_behind_5s"],
    "交互项": ["cleared_x_size", "spread2_x_count_imb"],
}


def group_ablation(S, y="y5", alpha=0.001):
    """每次去掉一组特征（交互项里含被去掉特征的也一起去掉），看 LODO 平均 IC 和测试日 IC。"""
    X = trade_X(S)
    out = {}
    for g, cols in [("全部 18 个", [])] + list(GROUPS.items()):
        drop = set(cols)
        if g == "这笔成交本身":
            drop |= {"cleared_x_size"}
        if g == "成交后的队伍":
            drop |= {"spread2_x_count_imb"}
        Xg = X.drop(columns=sorted(drop))
        s_, _ = lodo(lasso(alpha), Xg, S, y=y)
        _, p_ = fit_test(lasso(alpha), Xg, S, y=y)
        out[g] = (Xg.shape[1], s_.mean(), ic(p_, S.loc[S.day == TEST, y].to_numpy()))
    return out


def standardized_dev(S, cols, y="y5"):
    dev = S.day.isin(DEV).to_numpy()
    Z = StandardScaler().fit_transform(S.loc[dev, cols])
    yy = clip(S.loc[dev, y].to_numpy())
    return Z, yy - yy.mean()


def two_feature_demo(S, a="cleared", b="moved", y="y5"):
    """只用两个高度相关的特征：最小二乘、岭回归、Lasso 各给出什么系数。"""
    Z, yc = standardized_dev(S, [a, b], y)
    m = len(yc)
    c = Z.T @ yc / m                                  # 每个特征和目标的协方差（特征已标准化）
    r = float(Z[:, 0] @ Z[:, 1] / m)                  # 两个特征的相关系数
    closed = np.array([c[0] - r * c[1], c[1] - r * c[0]]) / (1 - r ** 2)
    rows = {"最小二乘（公式）": closed, "最小二乘（sklearn）": LinearRegression().fit(Z, yc).coef_}
    for lam in [0.05, 0.5]:
        rows[f"岭回归 λ = {lam}"] = np.linalg.solve(np.array([[1, r], [r, 1]]) + lam * np.eye(2), c)
    for al in [0.001, 0.002, 0.01, 0.05]:
        rows[f"Lasso α = {al}"] = Lasso(alpha=al, max_iter=100000, tol=1e-10).fit(Z, yc).coef_
    return c, r, rows


def fold_coefs(S, X, y="y5", alpha=0.05):
    """开发期 4 折里每一折的最小二乘系数和 Lasso 系数（特征标准化）。"""
    ols_c, las_c = [], []
    for d in DEV:
        tr = (S.day.isin(DEV) & (S.day != d)).to_numpy()
        Z = StandardScaler().fit_transform(X[tr]); yy = clip(S.loc[tr, y].to_numpy())
        ols_c.append(LinearRegression().fit(Z, yy).coef_)
        las_c.append(Lasso(alpha=alpha, max_iter=20000).fit(Z, yy).coef_)
    return pd.DataFrame(ols_c, columns=X.columns, index=DEV), pd.DataFrame(las_c, columns=X.columns, index=DEV)


def vif(S, X):
    """方差膨胀因子：相关矩阵的逆的对角元。"""
    C = np.corrcoef(X[S.day.isin(DEV).to_numpy()].T.to_numpy())
    return pd.Series(np.diag(np.linalg.inv(C)), index=X.columns)


# 复盘后的最终版：去掉过去 5 / 30 秒的中点变化（它和 markout 的关系每天变号），alpha 按开发期 LODO 平均 IC 最大选
FINAL_DROP = ["past_move_5s", "past_move_30s"]
FINAL_FEATS = [c for c in TRADE_FEATS if c not in FINAL_DROP]
FINAL_ALPHA = 0.01
ALPHAS = [1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15]


def final_X(S):
    return trade_X(S)[FINAL_FEATS]


def lodo_by_alpha(S, X, alphas=ALPHAS, y="y5"):
    rows = []
    for a in alphas:
        s_, _ = lodo(lasso(a), X, S, y=y)
        f, p = fit_test(lasso(a), X, S, y=y)
        rows.append((a, s_, s_.mean(), int((f.model.coef_ != 0).sum()), ic(p, S.loc[S.day == TEST, y].to_numpy())))
    return rows


def per_day_ic(S, X, cols, y="y5"):
    return pd.DataFrame({d: [ic(X.loc[(S.day == d).to_numpy(), c].to_numpy(), S.loc[S.day == d, y].to_numpy()) for c in cols]
                         for d in S.day.unique()}, index=cols)
