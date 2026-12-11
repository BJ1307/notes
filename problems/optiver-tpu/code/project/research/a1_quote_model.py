"""How are quote prices generated from theo? Find the lag L that best explains the quote mid, and the noise."""
import sys; sys.path.insert(0, "tools")
import numpy as np, pandas as pd
from tpulib import *
q = load_quotes(); TH = np.load(DATA/"theo.npy"); SYM = ["GPUNV","LIBAI","SPCE","ZAI"]
q["si"] = q.sym.map({s:i for i,s in enumerate(SYM)})
q["mid"] = (q.bid + q.ask)/2; q["spr"] = q.ask - q.bid
for s in SYM:
    d = q[q.sym==s]; i = d.si.iloc[0]
    print(f"\n{s}: n={len(d)} spread dist {d.spr.value_counts().head(5).to_dict()}  qty range {d.bq.min()}-{d.bq.max()}")
    best = []
    for L in [-7, 0, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 1000]:
        th = TH[(d.c0 - L).clip(0).values, i]
        res = d.mid.values - th
        best.append((L, res.std(), np.corrcoef(d.mid.values - TH[d.c7.values, i], TH[d.c7.values, i] - th)[0,1]))
    for L, sd, c in best: print(f"   L={L:5d}: std(mid - theo[c0-L]) = {sd:.4f}   corr(mid-theo_now, theo_now-theo[c0-L]) = {c:+.3f}")
