"""Exotic order encodings (could one order cover several symbols/sides?) and fast-competitor predictability."""
import sys; sys.path.insert(0, "tools")
import numpy as np, pandas as pd
from tpulib import *
q = load_quotes()
q["be"] = (q.theo_at_c7 - q.ask) * q.aq; q["se"] = (q.bid - q.theo_at_c7) * q.bq
opp = q[(q.se > 25) & (q.sym == "LIBAI")].copy()
def prog(fields_fn, k=6):
    sched, last = {}, -10**9
    for r in opp.itertuples():
        comp = int(r.c0) + k
        if comp - 5 <= last: continue
        for j, v in enumerate(fields_fn(r)): sched[comp - 5 + j] = v
        last = comp
    lines = ["if clock() == 0:"]
    for c, v in sorted(sched.items()):
        lines.append(f"    put({c-1}, {v})")
    lines += ['if get(clock(), "_none") == "_none":', "    idle", "else:", "    data(get(clock()))"]
    return "\n".join(lines) + "\n"
cases = {
  "normal":            lambda r: ['6', '"order"', '"LIBAI"', '"ask"', '100', str(int(r.bid))],
  "symbol list":       lambda r: ['6', '"order"', '["GPUNV", "LIBAI"]', '"ask"', '100', str(int(r.bid))],
  "side list":         lambda r: ['6', '"order"', '"LIBAI"', '["bid", "ask"]', '100', str(int(r.bid))],
  "symbol empty str":  lambda r: ['6', '"order"', '""', '"ask"', '100', str(int(r.bid))],
  "price list":        lambda r: ['6', '"order"', '"LIBAI"', '"ask"', '100', f'[{int(r.bid)}, {int(r.bid)}]'],
}
res = run_many({k: prog(f) for k, f in cases.items()})
for k, r in res.items(): print(f"{k:18s} {r}")
# fast competitor (tcomp == 7): predictable from anything visible by the bid field?
races = pd.read_csv("results/o5_races.csv")
races["prev_c7"] = races.c0 - 1   # placeholder, recompute from full quote list
qq = q.copy(); qq["gap"] = qq.c0 - qq.c7.shift()
races = races.merge(qq[["seq", "gap"]], on="seq")
races["b2b"] = races.gap == 1
races["fast"] = races.tcomp == 7
print("\nP(fast competitor) overall", round(races.fast.mean(), 3))
print("by back-to-back:", races.groupby("b2b").fast.agg(["mean", "size"]).round(3).to_dict())
print("by c0 parity:", races.groupby(races.c0 % 2).fast.mean().round(3).to_dict(), " by bid parity:", races.groupby(races.bid % 2).fast.mean().round(3).to_dict())
print("by symbol:", races.groupby("sym").fast.mean().round(3).to_dict())
print("by seq mod 10:", races.groupby(races.seq % 10).fast.mean().round(3).to_dict())
