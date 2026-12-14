"""合成的逐笔数据（报价和成交），用来演示对齐、重采样、微观结构特征、清洗、日内季节性的标准化，以及处理速度的估算。只用来核对页面。"""
import math
import time

import numpy as np
import pandas as pd

import tick_exam as E

DAY = pd.Timestamp("2026-03-02")
OPEN, CLOSE = DAY + pd.Timedelta("09:30:00"), DAY + pd.Timedelta("16:00:00")


def intensity_shape(frac):
    """日内的 U 形：开盘、收盘时活跃，中午清淡。frac 是一天里已经过去的比例（0 到 1）。"""
    return 0.55 + 1.8 * (frac - 0.5) ** 2 * 4 / 2


def simulate(syms=("AAA", "BBB", "CCC"), quotes_per_day=(30000, 12000, 6000), trade_ratio=0.12,
             px0=(50.0, 120.0, 20.0), tick=0.01, seed=0, dirty=True):
    """每只股票：报价按日内 U 形强度到达；中间价是随机游走（以 tick 为单位）；价差 1 到 3 个 tick。
    成交按报价数的一定比例到达，方向随机，价格在买价或卖价（少数在中间）；成交后报价跟着变（成交的价格影响）。
    dirty=True 时加入几类脏数据：交叉报价、价格为 0 的成交、盘前盘后的成交、重复记录。"""
    rng = np.random.default_rng(seed)
    secs = (CLOSE - OPEN).total_seconds()
    qs, ts_ = [], []
    for sym, nq, p0 in zip(syms, quotes_per_day, px0):
        # 用"稀疏化"按 U 形强度抽时间点
        cand = np.sort(rng.uniform(0, secs, int(nq * 1.6)))
        keep = rng.random(len(cand)) < intensity_shape(cand / secs) / 1.45
        qt = cand[keep]
        n = len(qt)
        steps = rng.choice([-1, 0, 1], size=n, p=[0.3, 0.4, 0.3])
        bid_ticks = np.round(p0 / tick) + np.cumsum(steps)          # 买价以 tick 为单位做随机游走
        spread_t = rng.choice([1, 2, 3], size=n, p=[0.6, 0.3, 0.1])
        bid = bid_ticks * tick
        ask = (bid_ticks + spread_t) * tick
        bsz = rng.integers(1, 20, n) * 100
        asz = rng.integers(1, 20, n) * 100
        q = pd.DataFrame({"ts": OPEN + pd.to_timedelta(qt, unit="s"), "sym": sym, "bid": np.round(bid, 2), "ask": np.round(ask, 2),
                          "bsz": bsz, "asz": asz})
        qs.append(q)
        nt = int(n * trade_ratio)
        idx = np.sort(rng.integers(1, n, nt))
        lag = rng.uniform(0.0005, 0.2, nt)                       # 成交发生在某个报价之后不久
        tt = qt[idx] + np.minimum(lag, np.r_[np.diff(qt), 1.0][idx] * 0.9)
        side = rng.choice([-1, 1], size=nt)
        at_mid = rng.random(nt) < 0.05
        b_, a_ = bid[idx], ask[idx]
        px = np.where(side > 0, a_, b_)
        px = np.where(at_mid, (a_ + b_) / 2, px)
        qty = rng.integers(1, 10, nt) * 100
        ts_.append(pd.DataFrame({"ts": OPEN + pd.to_timedelta(tt, unit="s"), "sym": sym, "px": np.round(px, 3), "qty": qty, "true_side": side}))
    quotes = pd.concat(qs, ignore_index=True)
    trades = pd.concat(ts_, ignore_index=True)
    if dirty:
        crossed = quotes.sample(40, random_state=seed).copy(); crossed["bid"] = crossed["ask"] + 0.02
        zero = trades.sample(5, random_state=seed).copy(); zero["px"] = 0.0
        pre = trades.sample(20, random_state=seed + 1).copy(); pre["ts"] = DAY + pd.Timedelta("08:00:00") + pd.to_timedelta(rng.uniform(0, 5000, 20), unit="s")
        dup = trades.sample(30, random_state=seed + 2).copy()
        quotes = pd.concat([quotes, crossed], ignore_index=True)
        trades = pd.concat([trades, zero, pre, dup], ignore_index=True)
    return trades.sort_values("ts", ignore_index=True), quotes.sort_values("ts", ignore_index=True)


def clean(trades, quotes):
    """清洗：只留常规时段；去掉价格不为正、交叉或锁定的报价、完全重复的记录。返回清洗后的数据和每一步去掉了多少。"""
    log = {}
    n0 = len(trades)
    trades = trades[(trades["ts"] >= OPEN) & (trades["ts"] < CLOSE)]
    log["盘前盘后的成交"] = n0 - len(trades)
    n0 = len(trades); trades = trades[trades["px"] > 0]; log["价格不为正的成交"] = n0 - len(trades)
    n0 = len(trades); trades = trades.drop_duplicates(); log["重复的成交记录"] = n0 - len(trades)
    n0 = len(quotes); quotes = quotes[(quotes["bid"] > 0) & (quotes["ask"] > quotes["bid"])]; log["交叉或锁定的报价"] = n0 - len(quotes)
    return trades.reset_index(drop=True), quotes.reset_index(drop=True), log


def features(m, bars_, quotes):
    """每根 1 分钟 bar 的微观结构特征：成交方向不平衡、有效价差、中间价收益、订单流不平衡（OFI，只用最优档）、盘口量不平衡、已实现波动。"""
    m = m.copy()
    m["bar"] = m["ts"].dt.floor("1min")
    f = m.groupby(["sym", "bar"]).agg(signed_vol=("qty", lambda s: 0), eff_spread=("eff_spread", "mean"))
    sv = (m["sign"] * m["qty"]).groupby([m["sym"], m["bar"]]).sum()
    tv = m.groupby(["sym", "bar"])["qty"].sum()
    f["trade_imb"] = sv / tv
    f = f.drop(columns="signed_vol")
    q = quotes.sort_values(["sym", "ts"]).copy()
    q["bar"] = q["ts"].dt.floor("1min")
    g = q.groupby("sym")
    pb, pa, sb, sa = g["bid"].shift(), g["ask"].shift(), g["bsz"].shift(), g["asz"].shift()
    e_b = np.where(q["bid"] > pb, q["bsz"], np.where(q["bid"] == pb, q["bsz"] - sb, -sb))
    e_a = np.where(q["ask"] < pa, q["asz"], np.where(q["ask"] == pa, q["asz"] - sa, -sa))
    q["ofi"] = np.nan_to_num(e_b - e_a)
    q["mid"] = (q["bid"] + q["ask"]) / 2
    q["imb"] = (q["bsz"] - q["asz"]) / (q["bsz"] + q["asz"])
    q["lr"] = np.log(q["mid"]).groupby(q["sym"]).diff()
    qq = q.groupby(["sym", "bar"]).agg(ofi=("ofi", "sum"), book_imb=("imb", "last"), rv=("lr", lambda x: float(np.sqrt(np.nansum(x ** 2)))),
                                       mid_last=("mid", "last"), n_quotes=("mid", "size"))
    f = f.join(qq, how="outer")
    f["mid_ret"] = np.log(f["mid_last"]).groupby(level="sym").diff()
    return f


def seasonality(n_days=20, syms=("AAA",), seed=10):
    """用过去 n_days 天估计每个时刻（分钟）的平均成交笔数，作为日内的季节性基准。"""
    prof = []
    for d in range(n_days):
        tr, _ = simulate(syms=syms, quotes_per_day=(30000,), px0=(50.0,), seed=seed + d, dirty=False)
        c = tr.groupby(tr["ts"].dt.floor("1min")).size()
        c.index = (c.index - c.index.normalize())
        prof.append(c)
    P = pd.concat(prof, axis=1).fillna(0)
    return P.mean(axis=1)


# ---------- 速度 ----------

def bench(n=1_000_000, seed=0):
    """同样的工作（逐条报价更新中间价、价差、时间加权价差的累加），纯 Python 循环、numpy 向量化各用多少纳秒一条。"""
    rng = np.random.default_rng(seed)
    bid = 100 + np.cumsum(rng.choice([-0.01, 0, 0.01], n))
    ask = bid + rng.choice([0.01, 0.02], n)
    ts = np.cumsum(rng.exponential(0.01, n))
    bl, al, tl = bid.tolist(), ask.tolist(), ts.tolist()
    t0 = time.perf_counter()
    acc = 0.0; mids = 0.0
    for i in range(n - 1):
        mids += (bl[i] + al[i]) * 0.5
        acc += (al[i] - bl[i]) * (tl[i + 1] - tl[i])
    t1 = time.perf_counter()
    mid = (bid + ask) * 0.5
    acc2 = np.sum((ask[:-1] - bid[:-1]) * np.diff(ts)); m2 = mid[:-1].sum()
    t2 = time.perf_counter()
    return {"python_ns": (t1 - t0) / n * 1e9, "numpy_ns": (t2 - t1) / n * 1e9, "same": abs(acc - acc2) < 1e-6 * abs(acc2) and abs(mids - m2) < 1e-6 * abs(m2)}


def bench_pandas_groupby(n=2_000_000, nsym=3000, seed=0):
    """pandas 按股票、按分钟分组聚合的速度（纳秒一条）。"""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"sym": rng.integers(0, nsym, n), "minute": rng.integers(0, 390, n), "x": rng.normal(size=n)})
    t0 = time.perf_counter()
    df.groupby(["sym", "minute"])["x"].agg(["sum", "last", "size"])
    return (time.perf_counter() - t0) / n * 1e9


DAILY_TAQ = {"trades": 69e6, "quotes": 1.9e9, "nbbo": 330e6}   # NYSE Daily TAQ 规格 v4.0 里的"典型记录数"（全部美股）


def estimate(share=0.8, ns_per_event=None, passes=20):
    """前 3000 只股票约占全部记录的 share。按每条记录的处理时间估算一天要多久（秒）。"""
    ev_q = DAILY_TAQ["quotes"] * share
    ev_t = DAILY_TAQ["trades"] * share
    out = {}
    for name, ns in ns_per_event.items():
        out[name] = (ev_q + ev_t) * ns * 1e-9 * (passes if name == "numpy 向量化（每个特征一遍）" else 1)
    return ev_q, ev_t, out
