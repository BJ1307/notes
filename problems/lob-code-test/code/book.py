"""Part 1：逐单重建订单簿（每个价位保留先进先出的排队顺序）。

replay(df, levels=5, track=False)
    输入：一天的原始订单更新（timestamp, side, action, id, price, quantity）
    输出：每一行更新之后的最优 levels 档 bp*/bq*/ap*/aq*，外加原始的 timestamp/price/side/action。
    track=True 时额外返回 info：每行删除/修改发生在哪个价位、是否最优档、在队伍第几位。

两条规则是按常见交易所做的假设（题目文档没有规定）：
- 同价减量：保留排队位置；
- 改价或加量：失去优先权，排到新价位的队尾。
"""
import numpy as np
import pandas as pd
from collections import OrderedDict


def replay(df, levels=5, track=False):
    orders = {"b": {}, "a": {}}                 # side -> id -> [price, qty]
    queues = {"b": {}, "a": {}}                 # side -> price -> OrderedDict(id -> qty)，保持先来后到
    agg = {"b": {}, "a": {}}                    # side -> price -> 该价位总量
    out = np.zeros((len(df), 4 * levels), dtype=np.int64)
    info = []                                   # 每行：(动作, 是否在最优档, 在队伍第几位, ...)
    ts, sd, ac, ids, px, qt = (df[c].to_numpy() for c in ["timestamp", "side", "action", "id", "price", "quantity"])
    for i in range(len(df)):
        s, a, oid, p, q = sd[i], ac[i], ids[i], px[i], qt[i]
        o, Q, A = orders[s], queues[s], agg[s]
        ev = None
        if a == "a":
            o[oid] = [p, q]; Q.setdefault(p, OrderedDict())[oid] = q; A[p] = A.get(p, 0) + q
        elif a == "d":
            op, oq = o.pop(oid)
            if track:
                best = max(A) if s == "b" else min(A)
                ev = ("d", op == best, list(Q[op].keys()).index(oid), oq, op)
            del Q[op][oid]
            if not Q[op]: del Q[op]
            A[op] -= oq
            if A[op] == 0: del A[op]
        else:  # modify
            op, oq = o[oid]
            if track:
                best = max(A) if s == "b" else min(A)
                ev = ("m", op == best, list(Q[op].keys()).index(oid), oq, op, p, q)
            if p == op and q <= oq:             # 同价减量：保留排队位置（假设）
                Q[op][oid] = q; A[op] += q - oq
            else:                               # 改价或加量：排到队尾（假设）
                del Q[op][oid]
                if not Q[op]: del Q[op]
                A[op] -= oq
                if A[op] == 0: del A[op]
                Q.setdefault(p, OrderedDict())[oid] = q; A[p] = A.get(p, 0) + q
            o[oid] = [p, q]
        bids = sorted(agg["b"].items(), reverse=True)[:levels]
        asks = sorted(agg["a"].items())[:levels]
        for k, (pp, qq) in enumerate(bids): out[i, 2*k], out[i, 2*k+1] = pp, qq
        for k, (pp, qq) in enumerate(asks): out[i, 2*levels+2*k], out[i, 2*levels+2*k+1] = pp, qq
        if track: info.append(ev)
    cols = [f"{x}{k}" for k in range(levels) for x in ("bp", "bq")] + [f"{x}{k}" for k in range(levels) for x in ("ap", "aq")]
    book = pd.DataFrame(out, columns=cols)
    book.insert(0, "timestamp", ts); book.insert(1, "price", px); book.insert(2, "side", sd); book.insert(3, "action", ac)
    return (book, info) if track else book
