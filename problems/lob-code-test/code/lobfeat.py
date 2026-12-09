"""逐单回放 + 每秒网格上的特征和目标（EDA 和其他题目的对比实验用）。

replay_events(df)           -> 每一行事件之后的盘口、队列信息、事件类别
grid_features(ev, times)    -> 在给定时刻（as-of）取特征和未来目标
race_features(ev, times)    -> "排队竞赛"：哪一边的最优档先被吃空
"""
import numpy as np
import pandas as pd
from collections import OrderedDict

TICK = 5
# 事件类别
ADD_INSIDE, ADD_BEST, ADD_DEEP, REM_FRONT, REM_BACK, REM_DEEP = range(6)
CAT_NAMES = ["add_inside", "add_best", "add_deep", "rem_front", "rem_back", "rem_deep"]


def replay_events(df, levels=5):
    n = len(df)
    orders = {"b": {}, "a": {}}
    queues = {"b": {}, "a": {}}
    agg = {"b": {}, "a": {}}
    bp = np.zeros((n, levels)); bq = np.zeros((n, levels)); ap = np.zeros((n, levels)); aq = np.zeros((n, levels))
    nb = np.zeros(n); na = np.zeros(n); fb = np.zeros(n); fa = np.zeros(n)
    cat = np.full(n, -1); qty = np.zeros(n); depleted = np.zeros(n)   # depleted：最优档被队首删除删空
    ts, sd, ac, ids, px, qt = (df[c].to_numpy() for c in ["timestamp", "side", "action", "id", "price", "quantity"])
    best = {"b": None, "a": None}

    def is_better(s, p, ref):
        return ref is None or (p > ref if s == "b" else p < ref)

    for i in range(n):
        s, a, oid, p, q = sd[i], ac[i], ids[i], px[i], qt[i]
        o, Q, A = orders[s], queues[s], agg[s]
        bst = best[s]
        if a == "a" or (a == "m" and q > o[oid][1]):
            if a == "m":                                   # 加量：当作新增差额，失去优先权
                op, oq = o[oid]
                del Q[op][oid]; A[op] -= oq
                Q[op][oid] = q; A[op] += q; o[oid] = [p, q]
                add_q, add_p = q - oq, op
            else:
                o[oid] = [p, q]; Q.setdefault(p, OrderedDict())[oid] = q; A[p] = A.get(p, 0) + q
                add_q, add_p = q, p
            if is_better(s, add_p, bst) and add_p != bst:
                cat[i] = ADD_INSIDE
            elif add_p == bst:
                cat[i] = ADD_BEST
            else:
                cat[i] = ADD_DEEP
            qty[i] = add_q
        else:                                              # 删除或减量
            op, oq = o[oid]
            pos = next(k for k, x in enumerate(Q[op]) if x == oid) if op == bst else -1
            removed = oq if a == "d" else oq - q
            if a == "d":
                del o[oid]; del Q[op][oid]
                if not Q[op]: del Q[op]
            else:
                Q[op][oid] = q; o[oid] = [p, q]
            A[op] -= removed
            if A[op] == 0: del A[op]
            if op == bst:
                cat[i] = REM_FRONT if pos == 0 else REM_BACK
                if pos == 0 and op not in A: depleted[i] = 1
            else:
                cat[i] = REM_DEEP
            qty[i] = removed
        best["b"] = max(agg["b"]) if agg["b"] else None
        best["a"] = min(agg["a"]) if agg["a"] else None
        bl = sorted(agg["b"].items(), reverse=True)[:levels]
        al = sorted(agg["a"].items())[:levels]
        for k, (pp, qq) in enumerate(bl): bp[i, k], bq[i, k] = pp, qq
        for k, (pp, qq) in enumerate(al): ap[i, k], aq[i, k] = pp, qq
        if best["b"] is not None:
            qb = queues["b"][best["b"]]; nb[i] = len(qb); fb[i] = next(iter(qb.values()))
        if best["a"] is not None:
            qa = queues["a"][best["a"]]; na[i] = len(qa); fa[i] = next(iter(qa.values()))
    bull = np.where(sd == "b", 1.0, -1.0)                 # 买方新增看涨
    sign = np.where(np.isin(cat, [REM_FRONT, REM_BACK, REM_DEEP]), -bull, bull)
    return dict(ts=ts, side=sd, bp=bp, bq=bq, ap=ap, aq=aq, nb=nb, na=na, fb=fb, fa=fa,
                cat=cat, qty=qty, sign=sign, depleted=depleted)


def _asof(ts, t):
    return np.searchsorted(ts, t, side="right") - 1


def grid_features(ev, times):
    """在 times（微秒）每个时刻已知的特征，加上未来目标。"""
    ts = ev["ts"]; bp, bq, ap, aq = ev["bp"], ev["bq"], ev["ap"], ev["aq"]
    mid = (bp[:, 0] + ap[:, 0]) / 2
    i = _asof(ts, times)
    F = {}
    b0, a0 = bq[i, 0], aq[i, 0]
    spread = (ap[i, 0] - bp[i, 0]) / TICK
    F["imb1"] = (b0 - a0) / (b0 + a0)
    F["imb2"] = (bq[i, 1] - aq[i, 1]) / (bq[i, 1] + aq[i, 1] + 1e-9)
    w = np.array([1, .5, .25, .125, .0625])
    db, da = (bq[i] * w).sum(1), (aq[i] * w).sum(1)
    F["imb_depth"] = (db - da) / (db + da)
    F["spread2"] = (spread >= 2).astype(float)
    F["norders_imb"] = (ev["nb"][i] - ev["na"][i]) / (ev["nb"][i] + ev["na"][i])
    F["front_share_diff"] = ev["fa"][i] / a0 - ev["fb"][i] / b0      # 卖一队首是大单 -> 更难被吃空
    F["log_depth_best"] = np.log(b0 + a0)
    # 价格历史
    for W in (1, 5, 30, 60):
        j = _asof(ts, times - W * 1_000_000)
        F[f"dmid_{W}s"] = (mid[i] - mid[np.maximum(j, 0)]) / TICK
    chg = np.flatnonzero(np.diff(mid) != 0) + 1                     # 中点变化的行号
    k = np.searchsorted(chg, i, side="right") - 1
    last = np.where(k >= 0, chg[np.maximum(k, 0)], 0)
    F["log_time_since_move"] = np.log1p((times - ts[last]) / 1e6)
    F["last_move_dir"] = np.sign(mid[last] - mid[np.maximum(last - 1, 0)])
    cm = np.concatenate([[0], np.cumsum(np.diff(mid) != 0)])
    j60 = _asof(ts, times - 60_000_000)
    F["moves_60s"] = cm[i] - cm[np.maximum(j60, 0)]
    j10 = _asof(ts, times - 10_000_000)
    F["log_msgs_10s"] = np.log1p(i - j10)
    F["hour"] = times / 3.6e9
    # 各类事件在窗口内带方向的流量（+ 表示看涨）
    signed = ev["sign"] * ev["qty"]
    for c, name in enumerate(CAT_NAMES):
        cs = np.cumsum(np.where(ev["cat"] == c, signed, 0.0))
        for W in (1, 5, 30):
            j = _asof(ts, times - W * 1_000_000)
            F[f"{name}_{W}s"] = cs[i] - cs[np.maximum(j, 0)]
    csd = np.cumsum(ev["depleted"] * np.where(ev["side"] == "a", 1.0, -1.0))  # 卖一被打空 = 看涨
    for W in (1, 5, 30):
        j = _asof(ts, times - W * 1_000_000)
        F[f"depleted_{W}s"] = csd[i] - csd[np.maximum(j, 0)]
    # Cont–Kukanov–Stoikov 订单流不平衡（OFI），逐事件计算最优档
    pb, qb_, pa, qa_ = bp[:, 0], bq[:, 0], ap[:, 0], aq[:, 0]
    e = np.zeros(len(ts))
    e[1:] = ((pb[1:] >= pb[:-1]) * qb_[1:] - (pb[1:] <= pb[:-1]) * qb_[:-1]
             - (pa[1:] <= pa[:-1]) * qa_[1:] + (pa[1:] >= pa[:-1]) * qa_[:-1])
    ce = np.cumsum(e)
    for W in (1, 5, 30):
        j = _asof(ts, times - W * 1_000_000)
        F[f"ofi_{W}s"] = ce[i] - ce[np.maximum(j, 0)]
    X = pd.DataFrame(F)
    # 目标（单位 tick）
    T = {}
    for h in (1, 2, 3, 5, 10, 30):
        T[f"y{h}"] = (mid[_asof(ts, times + h * 1_000_000)] - mid[i]) / TICK
    T["y_smooth"] = sum(T[f"y{h}"] for h in (1, 2, 3, 5, 10)) / 5      # 多个期限的平均
    nxt = chg[np.minimum(np.searchsorted(chg, i, side="right"), len(chg) - 1)]
    T["next_dir"] = np.sign(mid[nxt] - mid[i])
    T["half_spread"] = spread / 2
    return X, pd.DataFrame(T)


def race_features(ev, times, windows=(5, 30)):
    """排队竞赛：每边最优档的队伍，相对它的长度消耗得多快？"""
    ts = ev["ts"]; i = _asof(ts, times)
    best_rem = np.isin(ev["cat"], [REM_FRONT, REM_BACK])
    best_add = np.isin(ev["cat"], [ADD_BEST])
    F = {}
    for W in windows:
        j = np.maximum(_asof(ts, times - W * 1_000_000), 0)
        net = {}
        for s, q0 in (("b", ev["bq"][i, 0]), ("a", ev["aq"][i, 0])):
            on = ev["side"] == s
            rem = np.cumsum(np.where(best_rem & on, ev["qty"], 0.0)); add = np.cumsum(np.where(best_add & on, ev["qty"], 0.0))
            drain = (rem[i] - rem[j]) - (add[i] - add[j])              # 窗口内最优档的净流出
            net[s] = np.log((q0 + 1) / (np.maximum(drain, 0) + 1))      # 还能撑几个窗口（取对数）
        F[f"race_{W}s"] = net["b"] - net["a"]                           # 为正：卖一先空，看涨
    return pd.DataFrame(F)
