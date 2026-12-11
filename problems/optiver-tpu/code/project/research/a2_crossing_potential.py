"""Offline estimate: resting quotes that become profitable later because theo drifts ('theo crosses').
Window for quote i: from c0+12 (after the arrival race) to (next same-symbol c0) - 2.
A side is assumed already taken by the competitor if it had positive edge at arrival."""
import sys; sys.path.insert(0, "tools")
import numpy as np, pandas as pd
from tpulib import *
q = load_quotes(); TH = np.load(DATA/"theo.npy"); SYM = ["GPUNV","LIBAI","SPCE","ZAI"]
q["si"] = q.sym.map({s:i for i,s in enumerate(SYM)})
q["next_same"] = q.groupby("sym").c0.shift(-1).fillna(len(TH)).astype(int)
ev = []
for r in q.itertuples():
    th0 = TH[r.c7, r.si]
    a, b = r.c0 + 12, min(r.next_same - 2 - 6, len(TH) - 7)   # detection window; fill lands 6 clocks later
    if b <= a: continue
    th = TH[a:b, r.si]
    for side, unit, qty, taken in (("bid", th - r.ask, r.aq, th0 > r.ask), ("ask", r.bid - th, r.bq, r.bid > th0)):
        if taken: continue
        for X in (25, 50, 100, 200):
            hit = np.nonzero(unit * qty > X)[0]
            if len(hit):
                t = a + hit[0]
                fill_theo = TH[t + 6, r.si]
                e = ((fill_theo - r.ask) if side == "bid" else (r.bid - fill_theo)) * qty
                ev.append((X, r.sym, side, t, e))
ev = pd.DataFrame(ev, columns="X sym side t edge".split())
s = ev.groupby("X").agg(n=("edge","size"), edge=("edge","sum"))
s["net"] = s.edge - 25 * s.n
print(s.round(0))
print(ev[ev.X==50].groupby("sym").agg(n=("edge","size"), edge=("edge","sum")).round(0))
