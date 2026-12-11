"""Attribute a v4 run's PnL by order tag / symbol (offline, from the logged orders and the fill list)."""
import sys; sys.path.insert(0, "research"); sys.path.insert(0, "tools")
import numpy as np, pandas as pd
from gen_v4 import gen
from tpulib import run, logs, load_quotes, DATA
DT = {"chase": 7}
def attribute(show_state=False, **kw):
    prog = gen(LOG=True, **kw)
    r = run(prog)
    lg = logs(prog).splitlines()
    if show_state:
        for l in lg:
            if l.startswith("STATE"): print(l)
    L = [l.split() for l in lg if l.startswith("ORD")]
    o = pd.DataFrame([(int(x[1]), x[2], x[3], x[4], int(float(x[5]))) for x in L], columns="clk mode sym side seq".split())
    q = load_quotes().set_index("seq")
    TH = np.load(DATA / "theo.npy"); SYM = ["GPUNV", "LIBAI", "SPCE", "ZAI"]
    fills = set(r.fills)
    o["won"] = o.seq.isin(fills)
    o = o.sort_values("clk")
    o["dup"] = o.duplicated("seq", keep="last")
    def edge(row):
        if not row.won or row.dup or row.seq not in q.index: return 0.0
        qq = q.loc[row.seq]; si = SYM.index(row.sym); t = min(row.clk + DT.get(row.mode, 4), len(TH) - 1)
        if row.side == "x":
            return max((qq.bid - TH[t, si]) * min(100, qq.bq), (TH[t, si] - qq.ask) * min(100, qq.aq))
        return (qq.bid - TH[t, si]) * min(100, qq.bq) if row.side == "ask" else (TH[t, si] - qq.ask) * min(100, qq.aq)
    o["edge"] = o.apply(edge, axis=1)
    o["fee"] = 25 * (1 + o["mode"].isin(["chase", "Xd"]))
    o.loc[o["mode"] == "dump", "won"] = False
    g = o.groupby(["mode", "sym"]).agg(orders=("won", "size"), wins=("won", "sum"), edge=("edge", "sum"), fee=("fee", "sum"))
    g["net"] = g.edge - g.fee
    return r, o, g
if __name__ == "__main__":
    r, o, g = attribute(True, FBAUTO=True, FB=10, Q=100000)
    print(r)
    print(g.round(0).to_string())
    print("total est edge", round(o.edge.sum()), " fees", o.fee.sum())
