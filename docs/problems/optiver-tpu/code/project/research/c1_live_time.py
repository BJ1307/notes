"""C1: when does a quote go live at the exchange, relative to the clock its seq reaches us (c0)?
Hypothesis from reading the matching code: an order is matched against the latest quote of its symbol whose
exchange time <= arrival (+ a constant). If quotes queue on the wire, a queued quote could be live long before c0.
Test: oracle orders completing at k = -1 .. -12, split by how long the quote waited behind earlier quotes."""
import sys; sys.path.insert(0, "tools")
import numpy as np, pandas as pd
from tpulib import *
q = load_quotes()
q["gap"] = q.c0.diff().fillna(99)
run_len = []; n = 0
for g in q.gap:
    n = n + 1 if g == 8 else 0
    run_len.append(n)
q["chain"] = run_len                         # number of back-to-back predecessors
q["be"] = (q.theo_at_c7 - q.ask) * q.aq
q["se"] = (q.bid - q.theo_at_c7) * q.bq
opp = q[np.maximum(q.be, q.se) > 40].copy()
opp["side"] = np.where(opp.be > opp.se, "bid", "ask")
opp["px"] = np.where(opp.side == "bid", opp.ask, opp.bid)
# keep opportunities far enough apart that oracle orders never overlap
keep = []; last = -100
for r in opp.itertuples():
    if r.c0 - last > 30:
        keep.append(r.Index); last = r.c0
opp = opp.loc[keep]
progs = {}
for k in (2, 0, -1, -2, -3, -4, -6, -9, -12):
    orders = [(int(r.c0) + k, r.sym, r.side, 100, int(r.px)) for r in opp.itertuples()]
    progs[k] = schedule_program(schedule_orders(orders))
res = run_many(progs)
rows = []
for k, r in sorted(res.items(), reverse=True):
    o = opp.assign(win=opp.seq.isin(set(r.fills)))
    d = dict(k=k, n=len(o), all=o.win.mean())
    for c in (0, 1, 2, 3):
        s = o[o.chain == c] if c < 3 else o[o.chain >= 3]
        d[f"chain{c}{'+' if c == 3 else ''} (n={len(s)})"] = s.win.mean()
    rows.append(d)
print(pd.DataFrame(rows).round(3).to_string(index=False))
