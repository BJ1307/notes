"""Where is the value we do NOT capture?  For every quote: the line state when its bid arrived, and what a
perfectly informed k = 7 order on its mispriced side would have netted."""
import sys; sys.path.insert(0, "research"); sys.path.insert(0, "tools")
import numpy as np, pandas as pd
from gen_v4 import gen
from tpulib import run, logs
from sim2 import load
kw = dict(FBAUTO=True, FB=10, Q=100000)
prog = gen(LOG=True, **kw); r = run(prog); lg = logs(prog).splitlines()
qs = pd.DataFrame([l.split()[1:] for l in lg if l.startswith("QS")], columns="seq st sside ready".split())
qs["seq"] = qs.seq.astype(float).astype(int)
qs["state"] = np.where(qs.st == "staged", "S-" + qs.sside, np.where(qs.st == "hdr", "F", "other:" + qs.st))
q = load().merge(qs[["seq", "state"]], on="seq", how="left")
q["filled"] = q.seq.isin(set(r.fills))
q["v_sell"] = (q.se7 - 25).clip(lower=0); q["v_buy"] = (q.be7 - 25).clip(lower=0)
q["v"] = q.v_sell + q.v_buy; q["side"] = np.where(q.v_buy > 0, "buy", "sell")
q["cls"] = pd.cut(q.tcomp, [0, 7, 8, 9, 10, 11, 98, 100], labels=["fast7", "A8", "A9", "B10", "C11", "D12+", "none"])
o = q[q.v > 0]
print(r)
print("total k=7 value (e>25, net):", round(o.v.sum()), "  in filled quotes:", round(o[o.filled].v.sum()))
t = o.groupby(["sym", "side", "state"]).agg(n=("v", "size"), value=("v", "sum"), got=("filled", "sum"))
t["value_got"] = o[o.filled].groupby(["sym", "side", "state"]).v.sum(); t = t.fillna(0)
t["missed"] = t.value - t.value_got
print(t[t.value > 1500].round(0).to_string())
m = o[~o.filled]
print("\nmissed value by competitor class x state"); print(m.pivot_table(index="cls", columns="state", values="v", aggfunc="sum", observed=True).fillna(0).round(0).to_string())
print("\nmissed by sym/side x cls"); print(m.pivot_table(index=["sym", "side"], columns="cls", values="v", aggfunc="sum", observed=True).fillna(0).round(0).to_string())
q.to_pickle("results/b6_states.pkl")
