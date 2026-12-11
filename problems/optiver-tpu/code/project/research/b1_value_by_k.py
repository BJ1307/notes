"""Full-information value of a (sym, side) taken at completion k, using measured competitor times."""
import sys; sys.path.insert(0, "tools")
import numpy as np, pandas as pd
from tpulib import load_quotes, DATA
SYM = ["GPUNV", "LIBAI", "SPCE", "ZAI"]
TH = np.load(DATA / "theo.npy")
q = load_quotes(); q["si"] = q.sym.map({s: i for i, s in enumerate(SYM)})
r = pd.read_csv("results/o5_races.csv")[["seq", "tcomp"]]
q = q.merge(r, on="seq", how="left"); q["tcomp"] = q.tcomp.fillna(99)
print(q.sym.value_counts().to_dict(), len(q))
for k in (6, 7, 8, 9, 10, 11):
    th = TH[np.minimum(q.c0 + k, len(TH) - 1), q.si]
    q[f"se{k}"] = (q.bid - th) * q.bq
    q[f"be{k}"] = (th - q.ask) * q.aq
rows = []
for s in SYM:
    for side in ("se", "be"):
        d = q[q.sym == s]
        row = dict(sym=s, side=side)
        for k in (6, 7, 9, 10):
            e = d[f"{side}{k}"]; win = d.tcomp > k
            for thr in (25, 40, 60):
                fire = e > thr
                row[f"k{k}_t{thr}"] = round(((e * win)[fire].sum() - 25 * fire.sum()) / 1000, 1)
        rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))
# P(win | k, edge bucket)
e = np.maximum(q.se7, q.be7)
q["eb"] = pd.cut(e, [0, 25, 50, 100, 200, 400, 800, 1e9])
print(pd.DataFrame({k: q.groupby("eb", observed=True).tcomp.apply(lambda s: (s > k).mean()) for k in range(6, 13)}).round(3))
print(q.groupby("eb", observed=True).size())
q.to_pickle("results/q_races.pkl")
