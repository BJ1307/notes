"""Does the time of the order's FIRST field matter? Same completion clock, header sent at different times."""
import sys; sys.path.insert(0, "tools")
import numpy as np, pandas as pd
from tpulib import *
q = load_quotes()
q["be"] = (q.theo_at_c7 - q.ask) * q.aq; q["se"] = (q.bid - q.theo_at_c7) * q.bq
opp = q[np.maximum(q.be, q.se) > 25].copy()
opp["side"] = np.where(opp.be > opp.se, "bid", "ask")
opp["qty"] = np.where(opp.side == "bid", opp.aq, opp.bq)
opp["px"] = np.where(opp.side == "bid", opp.ask, opp.bid)
opp["edge"] = np.maximum(opp.be, opp.se)
# keep opportunities whose previous quote started >= 30 clocks before, so headers fit without overlap
opp = opp[(opp.c0 - q.c0.shift().reindex(opp.index)).fillna(99) >= 0]
def prog(k, lead):
    """completion at c0+k; len,type at (c0+k-5-lead, c0+k-4-lead); then gap; then sym,side,qty,price on last 4 clocks."""
    sched = {}
    last = -10**9
    for r in opp.itertuples():
        comp = int(r.c0) + k
        f = [6, "order", r.sym, r.side, int(r.qty), int(r.px)]
        cl = [comp-5-lead, comp-4-lead, comp-3, comp-2, comp-1, comp]
        if cl[0] <= last:  # would overlap the previous order: skip
            continue
        for c, v in zip(cl, f): sched[c] = v
        last = comp
    return schedule_program(sched)
progs = {(k, lead): prog(k, lead) for k in (6, 7, 8, 9) for lead in (0, 1, 2, 5, 10, 20)}
res = run_many(progs)
out = []
for (k, lead), r in sorted(res.items()):
    won = opp.seq.isin(set(r.fills))
    out.append(dict(k=k, lead=lead, fills=r.trades, msgs=r.messages, rate=round(r.trades/max(r.messages,1),3),
                    r_edge_lt100=round(won[opp.edge<=100].sum()/max(1,(opp.edge<=100).sum()),3),
                    r_edge_gt100=round(won[opp.edge>100].sum()/max(1,(opp.edge>100).sum()),3), err=r.err[:60]))
print(pd.DataFrame(out).to_string(index=False))
