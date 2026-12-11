"""More exotic encodings: could ONE staged order serve both sides (negative qty, odd side values)?"""
import sys; sys.path.insert(0, "tools")
import numpy as np, pandas as pd
from tpulib import *
q = load_quotes()
q["se"] = (q.bid - q.theo_at_c7) * q.bq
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
B = lambda r: str(int(r.bid))
cases = {
  "normal sell":        lambda r: ['6', '"order"', '"LIBAI"', '"ask"', '100', B(r)],
  "bid qty -100":       lambda r: ['6', '"order"', '"LIBAI"', '"bid"', '-100', B(r)],
  "ask qty -100":       lambda r: ['6', '"order"', '"LIBAI"', '"ask"', '-100', B(r)],
  "side sell":          lambda r: ['6', '"order"', '"LIBAI"', '"sell"', '100', B(r)],
  "side both":          lambda r: ['6', '"order"', '"LIBAI"', '"both"', '100', B(r)],
  "side empty":         lambda r: ['6', '"order"', '"LIBAI"', '""', '100', B(r)],
  "side ASK":           lambda r: ['6', '"order"', '"LIBAI"', '"ASK"', '100', B(r)],
  "bid price -bid":     lambda r: ['6', '"order"', '"LIBAI"', '"bid"', '100', "-" + B(r)],
  "qty 50.5":           lambda r: ['6', '"order"', '"LIBAI"', '"ask"', '50.5', B(r)],
  "type quote":         lambda r: ['6', '"quote"', '"LIBAI"', '"ask"', '100', B(r)],
  "len8 quote msg":     lambda r: ['8', '"quote"', B(r), '1', B(r), '1', '"LIBAI"', '1'],
}
res = run_many({k: prog(f) for k, f in cases.items()})
for k, r in res.items(): print(f"{k:18s} {r}")
