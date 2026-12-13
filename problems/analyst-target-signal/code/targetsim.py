"""合成的分析师目标价面板：只用来演示数据处理和陷阱，信号强弱是人为设定的，不代表真实市场。"""
import numpy as np
import pandas as pd


def simulate(n_stocks=300, n_days=1260, n_analysts=60, seed=0, half_life=120, react=0.3, sigma_v=0.015,
             sigma_m=0.006, sigma_noise=0.01, bias_mean=0.12, bias_sd=0.08, err_sd=0.10, rate=1 / 90):
    """对数价格 = 对数基本面 V − 错误定价 m + 日噪声。V 是随机游走；m 是均值回复的 AR(1)。
    分析师看到 V（有自己的乐观偏差和误差），给出 12 个月目标价 = exp(V + 偏差 + 误差)。
    公布当天，价格对"目标价相对上一次的变化"有 react 比例的反应（公告效应）。"""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2019-01-01", periods=n_days)
    phi = 0.5 ** (1 / half_life)
    V = np.cumsum(rng.normal(0, sigma_v, (n_days, n_stocks)), axis=0) + np.log(rng.uniform(20, 200, n_stocks))
    m = np.zeros((n_days, n_stocks))
    m[0] = rng.normal(0, sigma_m / np.sqrt(1 - phi ** 2), n_stocks)
    for t in range(1, n_days):
        m[t] = phi * m[t - 1] + rng.normal(0, sigma_m, n_stocks)
    logp = V - m + rng.normal(0, sigma_noise, (n_days, n_stocks))
    bias = rng.normal(bias_mean, bias_sd, n_analysts)
    cover = [rng.choice(n_stocks, size=int(rng.integers(20, 40)), replace=False) for _ in range(n_analysts)]
    rows = []
    last = {}
    jump = np.zeros((n_days, n_stocks))
    for a in range(n_analysts):
        for s in cover[a]:
            t = int(rng.integers(0, 90))
            while t < n_days:
                tp = V[t, s] + bias[a] + rng.normal(0, err_sd)
                if (a, s) in last:
                    jump[t, s] += react * (tp - last[(a, s)]) / 8      # 公告日的价格反应（除以大约的覆盖人数）
                last[(a, s)] = tp
                rows.append((days[t], f"S{s:03d}", f"A{a:02d}", float(np.exp(tp)), t))
                t += int(rng.exponential(1 / rate)) + 1
    logp = logp + np.cumsum(jump, axis=0)
    est = pd.DataFrame(rows, columns=["ts", "stock", "analyst", "target", "day"]).sort_values("ts").reset_index(drop=True)
    px = pd.DataFrame(np.exp(logp), index=days, columns=[f"S{s:03d}" for s in range(n_stocks)])
    return est, px, dict(bias=bias, m=m, V=V)


def forward_returns(px, dates, h=21, skip=0):
    """从 d 之后第 skip 个交易日的收盘到再往后 h 个交易日的对数收益。"""
    idx = px.index
    out = {}
    for d in dates:
        i = idx.get_loc(d) + skip
        if i + h < len(idx):
            out[d] = np.log(px.iloc[i + h] / px.iloc[i])
    return pd.DataFrame(out).T


def past_returns(px, dates, h=21):
    idx = px.index
    return pd.DataFrame({d: np.log(px.loc[d] / px.iloc[idx.get_loc(d) - h]) for d in dates}).T


def rank_ic(feat, fwd, col, neutral=None):
    """每个日期：特征和未来收益的横截面秩相关；neutral 给出时先对它做横截面回归取残差。"""
    ics = []
    for d, g in feat.groupby("date"):
        if d not in fwd.index:
            continue
        x = g.set_index("stock")[col]
        y = fwd.loc[d].reindex(x.index)
        ok = x.notna() & y.notna()
        x, y = x[ok], y[ok]
        if neutral is not None:
            z = neutral.loc[d].reindex(x.index)
            A = np.c_[np.ones(len(z)), z.to_numpy()]
            x = x - A @ np.linalg.lstsq(A, x.to_numpy(), rcond=None)[0]
        if len(x) > 20:
            ics.append(pd.Series(x).rank().corr(pd.Series(y.to_numpy(), index=x.index).rank()))
    return np.array(ics)


def issue_implied(est, px):
    """每条目标价在公布当天的隐含收益 log(目标价 / 当天收盘价)。"""
    p = px.stack()
    p.index.names = ["ts", "stock"]
    key = pd.MultiIndex.from_arrays([est.ts, est.stock])
    return np.log(est.target.to_numpy() / p.reindex(key).to_numpy())


def features_plus(est, px, dates, max_age=365):
    """在考场版的特征之外，再算：公布时的隐含收益的中位数、目标价的平均年龄。"""
    e = est.copy()
    e["ir_issue"] = issue_implied(est, px)
    out = []
    for d in dates:
        live = e[(e.ts <= d) & (e.ts > d - pd.Timedelta(days=max_age))].sort_values("ts").groupby(["stock", "analyst"]).last()
        g = live.groupby(level="stock")
        f = pd.DataFrame({"ir_issue_med": g["ir_issue"].median(), "age": g["ts"].apply(lambda s: (d - s).dt.days.mean())})
        f["date"] = d
        out.append(f.reset_index())
    return pd.concat(out, ignore_index=True)


def event_study(est, px, window=(-10, 30)):
    """每次修正（同一分析师对同一股票的第二次及以后的目标价）前后的累计对数收益，按上调、下调分组。"""
    e = est.sort_values("ts").copy()
    e["prev"] = e.groupby(["stock", "analyst"]).target.shift()
    e = e.dropna(subset=["prev"])
    e["up"] = e.target > e.prev
    lp = np.log(px)
    idx = {d: i for i, d in enumerate(px.index)}
    lo, hi = window
    res = {True: [], False: []}
    for ts, s, up in zip(e.ts, e.stock, e.up):
        i = idx[ts]
        if i + lo - 1 < 0 or i + hi >= len(px):
            continue
        path = lp[s].iloc[i + lo - 1: i + hi + 1].to_numpy()
        mkt = lp.iloc[i + lo - 1: i + hi + 1].mean(axis=1).to_numpy()
        res[up].append((path - path[0]) - (mkt - mkt[0]))
    return {k: np.mean(v, axis=0) for k, v in res.items()}, np.arange(lo - 1, hi + 1), {k: len(v) for k, v in res.items()}
