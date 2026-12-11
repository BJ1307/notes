"""Race reconstruction: for every opportunity, find the latest completion clock at which we still win.
That is the competitor's arrival (relative to c0) for that race. Then ask what it depends on."""
import sys; sys.path.insert(0, "tools")
import numpy as np, pandas as pd
from tpulib import *
q = load_quotes(); TH = np.load(DATA/"theo.npy"); SYM = ["GPUNV","LIBAI","SPCE","ZAI"]
q["be"] = (q.theo_at_c7 - q.ask) * q.aq; q["se"] = (q.bid - q.theo_at_c7) * q.bq
opp = q[np.maximum(q.be, q.se) > 0].copy()          # every quote with any positive edge
opp["side"] = np.where(opp.be > opp.se, "bid", "ask")
opp["qty"] = np.where(opp.side == "bid", opp.aq, opp.bq)
opp["px"] = np.where(opp.side == "bid", opp.ask, opp.bid)
opp["edge"] = np.maximum(opp.be, opp.se)
opp["unit"] = opp.edge / opp.qty
ks = list(range(6, 16))
progs = {k: schedule_program(schedule_orders([(int(r.c0)+k, r.sym, r.side, int(r.qty), int(r.px)) for r in opp.itertuples()])) for k in ks}
res = run_many(progs)
W = pd.DataFrame({k: opp.seq.isin(set(res[k].fills)).values for k in ks}, index=opp.index)
mono = (W.astype(int).diff(axis=1).fillna(0) <= 0).all(axis=1)
print("opportunities:", len(opp), " monotone win pattern (deterministic competitor time):", round(mono.mean(), 4))
opp["tcomp"] = W.sum(axis=1) + 6          # first k at which we lose (16 = never lost in range)
opp.to_csv("results/o5_races.csv", index=False)
print("\nP(win) by completion k:", W.mean().round(3).to_dict())
print("\ncompetitor arrival (first losing k) distribution:", opp.tcomp.value_counts().sort_index().to_dict())
print("\nmean competitor arrival by edge bucket:")
print(opp.groupby(pd.cut(opp.edge, [0, 10, 25, 50, 100, 200, 500, 1e9])).tcomp.agg(["mean", "median", "size"]).round(2))
print("\nby unit edge bucket:"); print(opp.groupby(pd.cut(opp.unit, [0, .25, .5, 1, 2, 4, 8, 1e9])).tcomp.agg(["mean","size"]).round(2))
print("\nby symbol/side:"); print(opp.groupby(["sym","side"]).tcomp.mean().round(2))
