"""Part 2（面试官期望的做法）的端到端流程：
订单更新 -> 逐单订单簿 -> 推断成交 -> 在成交时刻采样 -> 和交易动作对齐的目标 -> Lasso。
"""
import numpy as np
import pandas as pd
from collections import OrderedDict

TICK = 5


# ---------- 第 1 步：逐单回放（保留 FIFO 队列） ----------
def replay_l3(df):
    n = len(df)
    orders = {"b": {}, "a": {}}                       # side -> id -> [price, qty]
    queues = {"b": {}, "a": {}}                       # side -> price -> OrderedDict(id -> qty)，队首在前
    level = {"b": {}, "a": {}}                        # side -> price -> 总量
    out = {k: np.zeros(n) for k in ["bp0", "bq0", "ap0", "aq0", "bq1", "aq1", "nb0", "na0",
                                    "pos", "rm_qty", "cleared", "lvl_before", "inside_add"]}
    out["pos"][:] = -1                                # 被删的单在最优档队伍里的位置（-1 = 不是最优档的删除）
    ts, sd, ac, ids, px, qt = (df[c].to_numpy() for c in ["timestamp", "side", "action", "id", "price", "quantity"])
    for i in range(n):
        s, a, oid, p, q = sd[i], ac[i], ids[i], px[i], qt[i]
        O, Q, L = orders[s], queues[s], level[s]
        best = (max(L) if s == "b" else min(L)) if L else None
        if a == "a" or (a == "m" and q > O[oid][1]):          # 新单，或加量（排到队尾）
            if a == "m":
                op, oq = O[oid]; del Q[op][oid]; L[op] -= oq
            Q.setdefault(p, OrderedDict())[oid] = q; L[p] = L.get(p, 0) + q; O[oid] = [p, q]
            out["inside_add"][i] = best is None or (p > best if s == "b" else p < best)
        else:                                                  # 删除，或减量（保留位置）
            op, oq = O[oid]
            rm = oq if a == "d" else oq - q
            if op == best:
                out["pos"][i] = next(k for k, x in enumerate(Q[op]) if x == oid)
                out["lvl_before"][i] = L[op]
            if a == "d":
                del O[oid]; del Q[op][oid]
            else:
                Q[op][oid] = q; O[oid] = [op, q]
            L[op] -= rm
            if L[op] == 0:
                del L[op]; del Q[op]
                out["cleared"][i] = op == best
            out["rm_qty"][i] = rm
        bl = sorted(level["b"].items(), reverse=True)[:2]; al = sorted(level["a"].items())[:2]
        out["bp0"][i], out["bq0"][i] = bl[0] if bl else (0, 0)
        out["ap0"][i], out["aq0"][i] = al[0] if al else (0, 0)
        out["bq1"][i] = bl[1][1] if len(bl) > 1 else 0
        out["aq1"][i] = al[1][1] if len(al) > 1 else 0
        out["nb0"][i] = len(queues["b"][bl[0][0]]) if bl else 0
        out["na0"][i] = len(queues["a"][al[0][0]]) if al else 0
    ev = pd.DataFrame(out)
    ev.insert(0, "action", ac); ev.insert(0, "side", sd); ev.insert(0, "id", ids); ev.insert(0, "price", px)
    ev.insert(0, "qty", qt); ev.insert(0, "ts", ts)
    ev["mid"] = (ev.bp0 + ev.ap0) / 2
    return ev


# ---------- 第 2 步：从队列推断成交 ----------
def infer_trades(ev):
    """最优档队首的删除或减量视为成交。
    同一时间戳、同一方向的所有这类删除合成一笔主动单（可能扫过好几档）。"""
    hit = ev[ev.pos == 0].copy()
    hit["s"] = np.where(hit.side == "a", 1, -1)                 # 卖单被吃 = 买方主动
    g = hit.groupby(["ts", "s"]).agg(qty=("rm_qty", "sum"), orders=("rm_qty", "size"),
                                     levels_cleared=("cleared", "sum"), first_px=("price", "first"),
                                     last_px=("price", "last"), q_before=("lvl_before", "first"),
                                     first_row=("rm_qty", lambda x: x.index[0])).reset_index()
    return g


# ---------- 第 3–5 步：每笔成交采一个样本，特征（t 时刻已知）和目标 ----------
def _asof(ts, t):
    return np.searchsorted(ts, t, side="right") - 1


def trade_samples(ev, tr, horizons=(1, 2, 5, 10, 30)):
    ts = ev.ts.to_numpy(); t = tr.ts.to_numpy(); s = tr.s.to_numpy()
    i_after = _asof(ts, t)                                      # 这个时间戳上所有事件之后的状态
    i_before = tr.first_row.to_numpy() - 1                      # 主动单到来之前的状态
    E = {c: ev[c].to_numpy() for c in ["bp0", "bq0", "ap0", "aq0", "bq1", "aq1", "nb0", "na0", "mid"]}
    hit_q = np.where(s == 1, E["aq0"][i_after], E["bq0"][i_after])     # 被打那一侧的队伍
    opp_q = np.where(s == 1, E["bq0"][i_after], E["aq0"][i_after])
    hit_n = np.where(s == 1, E["na0"][i_after], E["nb0"][i_after])
    opp_n = np.where(s == 1, E["nb0"][i_after], E["na0"][i_after])
    spread = (E["ap0"][i_after] - E["bp0"][i_after]) / TICK
    X = pd.DataFrame({
        "size": np.log1p(tr.qty.to_numpy()),
        "orders_hit": np.log1p(tr.orders.to_numpy()),
        "frac_queue_eaten": tr.qty.to_numpy() / np.maximum(tr.q_before.to_numpy(), 1),
        "cleared": (tr.levels_cleared.to_numpy() > 0).astype(float),
        "moved": s * (E["mid"][i_after] - E["mid"][np.maximum(i_before, 0)]) / TICK,
        "qty_imb": (opp_q - hit_q) / (opp_q + hit_q),                   # >0：被打的一侧现在更薄
        "count_imb": (opp_n - hit_n) / (opp_n + hit_n),
        "log_hit_q": np.log1p(hit_q),
        "spread2": (spread >= 2).astype(float),
    })
    # 近期成交流，按这笔成交的方向取符号（只用 t 之前的成交）
    signed = s * tr.qty.to_numpy(); cs = np.concatenate([[0], np.cumsum(signed)])
    for W in (5, 30):
        j = np.searchsorted(t, t - W * 1_000_000, side="left")
        X[f"flow_{W}s"] = s * (cs[np.arange(len(t))] - cs[j])             # 窗口内同方向成交量
    X["log_gap_prev_trade"] = np.log1p(np.diff(t, prepend=t[0]) / 1e3)  # 离上一笔成交多少毫秒
    X["prev_same_dir"] = np.concatenate([[0], s[1:] * s[:-1]])
    for W in (5, 30):
        j = _asof(ts, t - W * 1_000_000)
        X[f"past_move_{W}s"] = s * (E["mid"][np.maximum(i_before, 0)] - E["mid"][np.maximum(j, 0)]) / TICK
    # 过去 5 秒最优档非队首的撤单（卖方撤 = 看涨），按 s 取符号
    canc = np.where((ev.pos.to_numpy() > 0), ev.rm_qty.to_numpy() * np.where(ev.side.to_numpy() == "a", 1, -1), 0.0)
    cc = np.cumsum(canc); j5 = _asof(ts, t - 5_000_000)
    X["cancel_behind_5s"] = s * (cc[np.maximum(i_before, 0)] - cc[np.maximum(j5, 0)])
    X["cleared_x_size"] = X.cleared * X["size"]
    X["spread2_x_count_imb"] = X.spread2 * X.count_imb
    # 目标：从能行动的那一刻起，沿主动方方向的 markout
    Y = pd.DataFrame({"half_spread": spread / 2})
    hit_touch = np.where(s == 1, E["ap0"][i_after], E["bp0"][i_after])
    for h in horizons:
        j = _asof(ts, t + h * 1_000_000)
        Y[f"y{h}"] = s * (E["mid"][j] - E["mid"][i_after]) / TICK
        Y[f"clear{h}"] = (s * (np.where(s == 1, E["ap0"][j], E["bp0"][j]) - hit_touch) > 0).astype(float)
    meta = pd.DataFrame({"t": t, "s": s})
    return pd.concat([meta, X, Y], axis=1)


# ---------- 第 6 步：精确排队模拟 ----------
def simulate_join(raw, ev, decisions, H=10_000_000, MARK=5_000_000):
    """每笔成交之后，在被打那一侧的最优价排到队尾；用每张订单的进出时间精确知道前面还剩谁。
    前面的人全部离开、又有同方向主动单打到这个价位时，才算成交；成交后 MARK 微秒按中点计盈亏。"""
    ts = ev.ts.to_numpy(); mid = ev.mid.to_numpy(); side = ev.side.to_numpy(); price = ev.price.to_numpy()
    asof = lambda t: np.searchsorted(ts, t, side="right") - 1
    idx = np.arange(len(raw))
    adds = raw[raw.action == "a"].assign(i=idx[raw.action == "a"]).set_index(["side", "id"]).i
    dels = raw[raw.action == "d"].assign(i=idx[raw.action == "d"]).set_index(["side", "id"]).i
    life = pd.DataFrame({"i_add": adds}).join(pd.DataFrame({"i_del": dels})).fillna(len(raw)).astype(int).reset_index()
    life["price"] = raw.loc[life.i_add, "price"].to_numpy()
    by_level = {k: g[["i_add", "i_del"]].to_numpy() for k, g in life.groupby(["side", "price"])}
    front_rm = np.flatnonzero(ev.pos.to_numpy() == 0)
    out = []
    for t, s in zip(decisions.t.to_numpy(), decisions.s.to_numpy()):
        sd = "a" if s == 1 else "b"; i0 = asof(t)
        P = ev.ap0.iat[i0] if s == 1 else ev.bp0.iat[i0]
        lv = by_level.get((sd, P))
        ahead = lv[(lv[:, 0] <= i0) & (lv[:, 1] > i0)] if lv is not None else np.empty((0, 2), int)
        i_ex = ahead[:, 1].max() if len(ahead) else i0
        k = np.searchsorted(front_rm, i_ex, side="right"); pnl = 0.0; filled = False
        while k < len(front_rm) and ts[front_rm[k]] <= t + H:
            j = front_rm[k]
            if side[j] == sd and s * (price[j] - P) >= 0:
                filled = True; pnl = s * (P - mid[asof(ts[j] + MARK)]) / 5; break
            k += 1
        out.append((filled, pnl))
    return np.array(out)
