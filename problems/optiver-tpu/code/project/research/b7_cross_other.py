"""Upper bound on crossing resting quotes of every symbol (theo drifts into a resting quote; nobody races it, R5).
For each quote not mispriced at arrival, look at the resting window [c0+8, next same-symbol c0-2] and record
the best edge reachable, and what a simple barrier rule (first clock with edge > thr) would earn."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
TH = np.load(ROOT / "data/theo.npy")
q = pd.read_pickle(ROOT / "results/q_races.pkl").sort_values("c0").reset_index(drop=True)
print(q.columns.tolist())
SYM = ["GPUNV", "LIBAI", "SPCE", "ZAI"]
rows = []
for si, s in enumerate(SYM):
    g = q[q.si == si].reset_index(drop=True)
    for i in range(len(g) - 1):
        r = g.iloc[i]; a, b = int(r.c0) + 8, int(g.c0[i + 1]) - 2
        if b <= a: continue
        th = TH[a:b + 1, si]
        th0 = TH[int(r.c0) + 7, si]
        for side, e in (("buy", (th - r.ask) * r.aq), ("sell", (r.bid - th) * r.bq)):
            e0 = (th0 - r.ask) * r.aq if side == "buy" else (r.bid - th0) * r.bq
            if e0 > 0: continue                      # raced at arrival
            for thr in (30, 40, 50, 75):
                hit = np.nonzero(e > thr)[0]
                rows.append((s, side, thr, e.max(), e[hit[0]] if len(hit) else 0.0, len(hit) > 0))
d = pd.DataFrame(rows, columns=["sym", "side", "thr", "emax", "ehit", "hit"])
print(d[d.thr == 30].groupby(["sym", "side"]).agg(n=("emax", "size"), best_gt50=("emax", lambda x: (x[x > 50] - 50).sum())))
print(d.groupby(["thr", "sym", "side"]).agg(n=("hit", "sum"), gross=("ehit", "sum")).unstack(0))
