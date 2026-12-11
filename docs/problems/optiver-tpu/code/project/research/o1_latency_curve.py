"""O1: with perfect information, how does the win rate depend on when our order completes (k clocks after the quote's seq field)?"""
import sys; sys.path.insert(0, "tools")
import numpy as np, pandas as pd
from tpulib import *
q = load_quotes()
q["be"] = (q.theo_at_c7 - q.ask) * q.aq
q["se"] = (q.bid - q.theo_at_c7) * q.bq
opp = q[np.maximum(q.be, q.se) > 25].copy()
opp["side"] = np.where(opp.be > opp.se, "bid", "ask")
opp["qty"] = np.where(opp.side == "bid", opp.aq, opp.bq)
opp["px"] = np.where(opp.side == "bid", opp.ask, opp.bid)
progs = {}
for k in range(-2, 12):
    orders = [(int(r.c0) + k, r.sym, r.side, int(r.qty), int(r.px)) for r in opp.itertuples()]
    progs[k] = schedule_program(schedule_orders(orders))
res = run_many(progs)
rows = []
for k, r in res.items():
    f = set(r.fills)
    o = opp.assign(win=opp.seq.isin(f))
    rows.append(dict(k=k, orders=len(opp), fills=r.trades, rate=r.trades/len(opp), edge=r.edge, net=r.net,
                     rate_buy=o[o.side=="bid"].win.mean(), rate_sell=o[o.side=="ask"].win.mean(), err=r.err[:80]))
df = pd.DataFrame(rows).sort_values("k")
print(df.round(3).to_string(index=False))
df.to_csv("results/o1_latency_curve.csv", index=False)
