"""P1: fill price semantics (limit better than needed).  L1: do quotes stay live after the race?"""
import sys; sys.path.insert(0, "tools")
import numpy as np, pandas as pd
from tpulib import *
q = load_quotes(); TH = np.load(DATA/"theo.npy"); SYM = ["GPUNV","LIBAI","SPCE","ZAI"]; SI = {s:i for i,s in enumerate(SYM)}
q["be"] = (q.theo_at_c7 - q.ask) * q.aq; q["se"] = (q.bid - q.theo_at_c7) * q.bq
opp = q[np.maximum(q.be, q.se) > 25].copy()
opp["side"] = np.where(opp.be > opp.se, "bid", "ask")
opp["qty"] = np.where(opp.side == "bid", opp.aq, opp.bq)
opp["px"] = np.where(opp.side == "bid", opp.ask, opp.bid)
# P1: at k=6 (always win), shift our limit by +x in the aggressive direction
progs = {}
for x in [0, 1, 5]:
    orders = [(int(r.c0)+6, r.sym, r.side, int(r.qty), int(r.px + (x if r.side == "bid" else -x))) for r in opp.itertuples()]
    progs[("P1", x)] = schedule_program(schedule_orders(orders))
# L1: quotes with next same-symbol quote >= 60 clocks later; send qty-1 buy at ask at c0+d (d after the race)
q["next_same"] = q.groupby("sym").c0.shift(-1)
cand = q[(q.next_same - q.c0) >= 60]
for d in [8, 15, 25, 40]:
    orders = [(int(r.c0)+d, r.sym, "bid", 1, int(r.ask)) for r in cand.itertuples()]
    # drop overlaps
    orders.sort(); keep, last = [], -10**9
    for o in orders:
        if o[0]-5 > last: keep.append(o); last = o[0]
    progs[("L1", d)] = (schedule_program(schedule_orders(keep)), len(keep))
res = run_many({k: (v[0] if isinstance(v, tuple) else v) for k, v in progs.items()})
for k, r in res.items():
    if k[0] == "P1":
        print(f"P1 limit +{k[1]} more aggressive: fills {r.trades}/{r.messages}  edge {r.edge:,.0f}")
for k, r in res.items():
    if k[0] == "L1":
        print(f"L1 buy 1 @ ask at c0+{k[1]:>2}: fills {r.trades}/{r.messages} = {r.trades/max(1,r.messages):.3f}")
