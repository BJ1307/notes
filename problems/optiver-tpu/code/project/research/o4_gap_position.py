"""Gap penalty: does it depend on WHERE the gap is, or how many gaps? Completion fixed at c0+7."""
import sys; sys.path.insert(0, "tools")
import numpy as np, pandas as pd
from tpulib import *
q = load_quotes()
q["be"] = (q.theo_at_c7 - q.ask) * q.aq; q["se"] = (q.bid - q.theo_at_c7) * q.bq
opp = q[np.maximum(q.be, q.se) > 25].copy()
opp["side"] = np.where(opp.be > opp.se, "bid", "ask")
opp["qty"] = np.where(opp.side == "bid", opp.aq, opp.bq)
opp["px"] = np.where(opp.side == "bid", opp.ask, opp.bid)
def prog(k, gaps_after):   # gaps_after: list of field indices after which to insert one idle clock
    sched, last = {}, -10**9
    for r in opp.itertuples():
        comp = int(r.c0) + k
        f = [6, "order", r.sym, r.side, int(r.qty), int(r.px)]
        cl, c = [], comp
        for j in range(5, -1, -1):
            cl.append(c); c -= 1
            if (j - 1) in gaps_after: c -= 1
        cl = cl[::-1]
        if cl[0] <= last: continue
        for cc, v in zip(cl, f): sched[cc] = v
        last = comp
    return schedule_program(sched)
cases = {"none": [], "after len": [0], "after type": [1], "after sym": [2], "after side": [3], "after qty": [4], "two gaps": [1, 3], "three gaps": [0, 2, 4]}
res = run_many({n: prog(7, g) for n, g in cases.items()})
for n, r in res.items():
    print(f"{n:12s} win rate {r.trades/max(1,r.messages):.3f}  ({r.trades}/{r.messages})")
