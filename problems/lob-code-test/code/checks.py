"""Part 2 用到的检验：成交推断有多可靠、延迟和被拆开的主动单；以及一个查表预测的小工具。"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq

import data
from data import DAYS


# ---------- 检验一：队首删除里有多少其实是撤单 ----------
def all_removals():
    return pd.concat([data.removals(d).assign(day=d) for d in DAYS], ignore_index=True)


def front_cancel_weight(R):
    """深档（不可能成交）的撤单里，队首订单被撤的相对倾向 w：
    假设长度为 L 的队伍里，队首订单被撤的权重是 w、其余每张是 1，则撤单落在队首的概率 = w / (w + L − 1)。
    用最大似然的矩条件：让模型预测的队首撤单总数等于实际数。"""
    deep = R[(~R.best) & (R.kind == "d") & (R.L >= 2)]
    F = (deep.pos == 0).sum()
    return brentq(lambda w: (w / (w + deep.L - 1)).sum() - F, 1e-6, 50), deep


def estimate_front_cancels(R, w):
    """把深档测出的 w 用到最优档：每观察到一个长度 L 的非队首撤单，预期伴随 w/(L−1) 个队首撤单。"""
    best = R[R.best & (R.kind == "d")]
    b2 = best[best.L >= 2]; back = b2[b2.pos > 0]
    cnt = back.groupby("L").size()
    est = float((cnt * w / (cnt.index - 1)).sum())
    return dict(front=int((best.pos == 0).sum()), front_L2=int((b2.pos == 0).sum()), L1=int((best.L == 1).sum()), est=est)


# ---------- 检验二：主动单被拆成几个时间戳；目标从多久之后开始算 ----------
def infer_trades_merged(ev, gap_us=1000):
    """同一方向、相隔不超过 gap_us 微秒的队首删除合成一笔主动单；决策时刻取这一串的最后一个时间戳。"""
    hit = ev[ev.pos == 0].copy()
    hit["s"] = np.where(hit.side == "a", 1, -1)
    hit["row"] = hit.index
    hit = hit.sort_values(["s", "ts", "row"])
    new = (hit.s != hit.s.shift()) | (hit.ts.diff() > gap_us)
    hit["grp"] = new.cumsum()
    g = hit.groupby("grp").agg(ts=("ts", "last"), s=("s", "first"), qty=("rm_qty", "sum"), orders=("rm_qty", "size"),
                               levels_cleared=("cleared", "sum"), first_px=("price", "first"), last_px=("price", "last"),
                               q_before=("lvl_before", "first"), first_row=("row", "first")).reset_index(drop=True)
    return g.sort_values(["ts", "s"]).reset_index(drop=True)


def merged_trade_table(gap_us=1000):
    from pipeline import trade_samples
    out = []
    for d in DAYS:
        ev = data.l3(d)
        sm = trade_samples(ev, infer_trades_merged(ev, gap_us)); sm.insert(0, "day", d)
        end = ev.ts.max()
        out.append(sm[(sm.t >= 60e6) & (sm.t < end - 60e6)])
    return pd.concat(out, ignore_index=True)


def delayed_markout(S, lat_us, horizon_us=5_000_000):
    """目标从 t + lat 开始算：沿主动方方向，从 t+lat 到 t+lat+horizon 的中点变化（tick）。"""
    y = np.zeros(len(S)); hs = np.zeros(len(S))
    for d in DAYS:
        ev = data.l3(d); ts = ev.ts.to_numpy(); mid = ev.mid.to_numpy(); m = (S.day == d).to_numpy()
        t = S.loc[m, "t"].to_numpy().astype(np.int64); s = S.loc[m, "s"].to_numpy()
        i0 = np.searchsorted(ts, t + lat_us, side="right") - 1
        i1 = np.searchsorted(ts, t + lat_us + horizon_us, side="right") - 1
        y[m] = s * (mid[i1] - mid[i0]) / 5
        hs[m] = (ev.ap0.to_numpy()[i0] - ev.bp0.to_numpy()[i0]) / 10
    return y, hs


def delayed_grid_target(G, lat_us, horizon_us=5_000_000):
    y = np.zeros(len(G))
    for d in DAYS:
        ev = data.events(d); ts = ev["ts"]; mid = (ev["bp"][:, 0] + ev["ap"][:, 0]) / 2; m = (G.day == d).to_numpy()
        t = G.loc[m, "t"].to_numpy().astype(np.int64)
        i0 = np.searchsorted(ts, t + lat_us, side="right") - 1
        i1 = np.searchsorted(ts, t + lat_us + horizon_us, side="right") - 1
        y[m] = (mid[i1] - mid[i0]) / 5
    return y


# ---------- 改进尝试：非参数查找表（micro-price 的思路） ----------
def table_pred(df_tr, df_te, cols, nbins=10, y="y5"):
    """把不平衡切成 nbins 档（价差单独一维），在训练集上算每个格子里目标的平均值，测试集查表。"""
    def keys(df):
        return pd.MultiIndex.from_arrays([df[c] if c == "spread2" else
                                          pd.cut(df[c], np.linspace(-1, 1, nbins + 1), include_lowest=True, labels=False) for c in cols])
    yt = np.clip(df_tr[y].to_numpy(), -3, 3)
    tab = pd.Series(yt, index=keys(df_tr)).groupby(level=list(range(len(cols)))).mean()
    return pd.Series(tab.reindex(keys(df_te)).to_numpy()).fillna(yt.mean()).to_numpy()
