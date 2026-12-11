"""C2: is the "fast competitor" (loss at k = 7 in ~11 % of races) really a competitor?
Reading the matching code suggested: an order is matched against the LATEST quote of its symbol that is live at the
order's effective arrival. A back-to-back quote B of the same symbol goes live at c0(A) + 7, so an order aimed at A
that arrives at k >= 7 is matched against B instead. Black-box test with oracle orders."""
import sys; sys.path.insert(0, "tools")
import numpy as np, pandas as pd
from tpulib import *
q = load_quotes().sort_values("c0").reset_index(drop=True)
q["nseq"] = q.seq.shift(-1); q["nc0"] = q.c0.shift(-1); q["nsym"] = q.sym.shift(-1)
q["nbid"] = q.bid.shift(-1); q["nask"] = q.ask.shift(-1); q["nbq"] = q.bq.shift(-1); q["naq"] = q.aq.shift(-1)
q["same_next"] = (q.nc0 - q.c0 == 8) & (q.nsym == q.sym)
q["nss"] = q.groupby("sym").c0.shift(-1) - q.c0
r = pd.read_csv("results/o5_races.csv")[["seq", "side", "px", "edge", "tcomp"]].merge(q, on="seq")
print("races:", len(r), " lost at k=7:", (r.tcomp == 7).sum(),
      " of which next same-symbol quote is back-to-back:", ((r.tcomp == 7) & r.same_next).sum())
print("all quotes: P(next quote back-to-back) =", round((q.nc0 - q.c0 == 8).mean(), 3),
      " P(and same symbol) by symbol:", q.groupby("sym").same_next.mean().round(3).to_dict())

# spaced subset of races whose next same-symbol quote is back-to-back
s = r[r.same_next].copy(); keep = []; last = -100
for x in s.itertuples():
    if x.c0 - last > 40: keep.append(x.Index); last = x.c0
s = s.loc[keep]
def prog(k, generous):
    orders = []
    for x in s.itertuples():
        px = (10 ** 6 if x.side == "bid" else 0.01) if generous else int(x.px)
        orders.append((int(x.c0) + k, x.sym, x.side, 100, px))
    return schedule_program(schedule_orders(orders))
res = run_many({(k, g): prog(k, g) for k in (5, 6, 7, 8) for g in (False, True)})
for (k, g), v in sorted(res.items()):
    f = set(v.fills)
    print(f"k={k} limit={'generous' if g else 'A price '}  orders {len(s)}  trades {v.trades:4d}  filled A {s.seq.isin(f).sum():4d}  filled B {s.nseq.isin(f).sum():4d}  edge {v.edge:10.0f}")
# with A's price as the limit, B fills exactly when B is at least as good
mk = np.where(s.side == "bid", s.nask <= s.px, s.nbid >= s.px)
print("B marketable against A's price:", int(mk.sum()))
