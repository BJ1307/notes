"""检验"最优档队首删除 = 成交"这条推断有多可靠。

做法：再回放一遍，每次删除或减量都记下 (是否最优档, 排队位置, 当时这个价位有几张单)。
深档不可能有成交，那里的删除全是撤单，可以测出"撤单发生在队首的概率 π(L)"（L 是队伍长度）。
假设最优档的撤单在队首的倾向和深档相同，就能估计最优档队首删除里有多少其实是撤单。
"""
import numpy as np
import pandas as pd
from collections import OrderedDict


def removal_log(df):
    orders = {"b": {}, "a": {}}; queues = {"b": {}, "a": {}}; agg = {"b": {}, "a": {}}
    out = []
    ts, sd, ac, ids, px, qt = (df[c].to_numpy() for c in ["timestamp", "side", "action", "id", "price", "quantity"])
    for i in range(len(df)):
        s, a, oid, p, q = sd[i], ac[i], ids[i], px[i], qt[i]
        o, Q, A = orders[s], queues[s], agg[s]
        if a == "a":
            o[oid] = [p, q]; Q.setdefault(p, OrderedDict())[oid] = q; A[p] = A.get(p, 0) + q
            continue
        op, oq = o[oid]
        best = max(A) if s == "b" else min(A)
        L = len(Q[op]); pos = list(Q[op].keys()).index(oid)
        if a == "d":
            out.append((i, s, op == best, pos, L, oq, "d"))
            del o[oid]; del Q[op][oid]
            if not Q[op]: del Q[op]
            A[op] -= oq
            if A[op] == 0: del A[op]
        else:
            if p == op and q <= oq:
                out.append((i, s, op == best, pos, L, oq - q, "m-"))
                Q[op][oid] = q; A[op] += q - oq
            else:
                del Q[op][oid]
                if not Q[op]: del Q[op]
                A[op] -= oq
                if A[op] == 0: del A[op]
                Q.setdefault(p, OrderedDict())[oid] = q; A[p] = A.get(p, 0) + q
            o[oid] = [p, q]
    return pd.DataFrame(out, columns=["row", "side", "best", "pos", "L", "qty", "kind"])
