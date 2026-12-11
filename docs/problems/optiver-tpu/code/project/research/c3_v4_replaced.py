"""C3: what happens in v4 when the quote it fires at is replaced in flight (next same-symbol quote back-to-back)?"""
import sys; sys.path.insert(0, "research"); sys.path.insert(0, "tools")
import numpy as np, pandas as pd
from attr_v4 import attribute
from tpulib import load_quotes
r, o, g = attribute(False, FBAUTO=True, FB=10, Q=100000)
q = load_quotes().sort_values("c0").reset_index(drop=True)
q["nseq"] = q.seq.shift(-1); q["same_next"] = (q.c0.shift(-1) - q.c0 == 8) & (q.sym.shift(-1) == q.sym)
o = o.merge(q[["seq", "same_next", "nseq", "c0"]], on="seq", how="left")
fills = set(r.fills)
arr = o[~o["mode"].str.startswith("X") & (o["mode"] != "dump") & (o["mode"] != "cdump")]
rep = arr[arr.same_next == True].copy()
rep["hitB"] = rep.nseq.isin(fills)
tgtB = set(o.seq)
rep["alsoB"] = rep.nseq.isin(tgtB)
print(r)
print("arrival orders:", len(arr), " target replaced in flight:", len(rep), f"({len(rep)/len(arr):.1%})")
print(rep.groupby("mode").agg(n=("hitB", "size"), B_filled=("hitB", "sum"), second_order_on_B=("alsoB", "sum")))
both = rep[rep.alsoB]
print("\nsecond orders sent at B after an order already matched against B:", len(both))
print(o[o.seq.isin(both.nseq)].groupby("mode").size().to_dict())
