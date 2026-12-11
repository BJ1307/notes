"""Attribute a v3 run's PnL by mode / symbol / side (offline, using the logged orders and the fill list)."""
import sys; sys.path.insert(0, "research"); sys.path.insert(0, "tools")
import numpy as np, pandas as pd
from gen_v3 import gen
from tpulib import run, logs, load_quotes, DATA

def attribute(**kw):
    prog = gen(LOG=True, **kw)
    r = run(prog)
    L = [l.split() for l in logs(prog).splitlines() if l.startswith("ORD")]
    o = pd.DataFrame([(int(x[1]), x[2], x[3], x[4], int(float(x[5]))) for x in L], columns="clk mode sym side seq".split())
    q = load_quotes().set_index("seq")
    TH = np.load(DATA / "theo.npy"); SYM = ["GPUNV", "LIBAI", "SPCE", "ZAI"]
    fills = set(r.fills)
    o["won"] = o.seq.isin(fills)
    # a quote can be filled by at most one of our orders; credit the last order that targeted it
    o = o.sort_values("clk")
    o["dup"] = o.duplicated("seq", keep="last")
    def edge(row):
        if not row.won or row.dup or row.seq not in q.index: return 0.0
        qq = q.loc[row.seq]; si = SYM.index(row.sym); t = min(row.clk + 4, len(TH) - 1)
        side = row.side if row.side != "x" else None
        if side is None:  # crossing: whichever side is profitable
            return max((qq.bid - TH[t, si]) * min(100, qq.bq), (TH[t, si] - qq.ask) * min(100, qq.aq))
        return (qq.bid - TH[t, si]) * min(100, qq.bq) if side == "ask" else (TH[t, si] - qq.ask) * min(100, qq.aq)
    o["edge"] = o.apply(edge, axis=1)
    g = o.groupby(["mode", "sym"]).agg(orders=("won", "size"), wins=("won", "sum"), edge=("edge", "sum"))
    g["net"] = g.edge - 25 * g.orders
    return r, o, g

if __name__ == "__main__":
    r, o, g = attribute(FBAUTO=True, FB=10)
    print(r)
    print(g.round(0).to_string())
    print("total est edge", round(o.edge.sum()), " orders", len(o))
