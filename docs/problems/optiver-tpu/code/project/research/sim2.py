"""Offline simulator of the line state machine (FREE / S5 staged), using the measured competitor time per race.

win(k) for the mispriced side of quote i  <=>  k < tcomp_i   (tcomp from results/o5_races.csv; 7 = fast competitor)
Effective completion k:
  S5 staged, price registered at the bid   -> 7       S5 staged, price registered at the ask -> 9
  FREE, header (6, order) sent blind at len -> 7 (F7)  FREE, '6' sent when the bid is seen     -> 9 (F9)
  S5, dump at the bid then contiguous order -> 10 (two fees)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SYM = ["GPUNV", "LIBAI", "SPCE", "ZAI"]
TH = np.load(ROOT / "data/theo.npy")


def load():
    q = pd.read_pickle(ROOT / "results/q_races.pkl").sort_values("c0").reset_index(drop=True)
    n = len(TH) - 1
    for k in (3, 5, 7, 8, 9, 10, 11):
        q[f"th{k}"] = TH[np.minimum(q.c0 + k, n), q.si]
    q["b"] = q.bid - q.th3                      # sell unit edge seen at the bid
    q["ua"] = q.th5 - q.ask                     # buy unit edge seen at the ask
    st = q.groupby("sym").agg(mb=("b", "mean"), spr=("ask", "mean"), sb=("bid", "mean"))
    st["spr"] = st.spr - st.sb
    q["z"] = (q.b - q.sym.map(st.mb)) / q.sym.map(st.spr)     # bid position in spreads (kappa units, sign flipped)
    q["spr"] = q.sym.map(st.spr)
    return q


def simulate(q, P, detail=False):
    """P: dict of policy parameters. Returns net and attribution."""
    FEE = 25.0
    slot = P.get("slot", "LIBAI")
    free_mode = P.get("free", "F7")            # F7 | F9 | F9then7 ...
    k1 = P.get("k1", 0.3)                      # S5 buy: fire at the bid if z < -k1
    sc = P.get("sc", None)                     # second chance: fire at the ask if ua*50 > sc  (None = off)
    sc_cap = P.get("sc_cap", 1e9)              # ... and expected edge / spr < cap
    us = P.get("us", 0.5)                      # sell threshold on unit edge (in $ / mean qty 50 -> edge 25)
    chase = P.get("chase", None)               # (lo, hi) band of expected edge/spr for dump+chase sells of chase_syms
    chase_syms = P.get("chase_syms", ("LIBAI",))
    f9_sell = P.get("f9_sell", (25, 1e9))      # F9: sell if expected edge in band (lo $, hi in spr units)
    f9_spec = P.get("f9_spec", {})             # F9: speculate on sym if z < -kappa
    f9_buy = P.get("f9_buy", 20)               # F9: after the ask, buy if ua*50 > this
    f7_buy_other = P.get("f7_buy_other", {})   # F7: defer-buy other symbols if z < -kappa (failure -> S5 of that symbol)
    f7_def = P.get("f7_def", 13)
    acc = {}
    def add(tag, x):
        a = acc.setdefault(tag, [0, 0.0]); a[0] += 1; a[1] += x
    state = "FREE"; ssym = slot
    free_at = -1                                # first clock at which the line can carry a new field
    for r in q.itertuples():
        c0 = r.c0
        sell_e = lambda k: (r.bid - getattr(r, f"th{k}")) * r.bq
        buy_e = lambda k: (getattr(r, f"th{k}") - r.ask) * r.aq
        win = lambda k: k < r.tcomp
        if state == "FREE" and free_at > c0 + (2 if free_mode == "F7" else 4):
            continue                            # line still busy with the previous order: this quote is skipped
        if state == "FREE":
            if free_mode == "F7":
                if r.b * 50 > us * 50:          # sell any symbol at k = 7
                    e = sell_e(7); add("F7sell", (e if win(7) and e > 0 else 0) - FEE); free_at = c0 + 8
                elif r.sym == slot:             # defer on the slot symbol: full info at k = 7
                    e = buy_e(7)
                    if e > f7_def: add("F7dfr", (e if win(7) else 0) - FEE); free_at = c0 + 8
                    else: state, ssym = "S5", slot
                elif r.sym in f7_buy_other and r.z < -f7_buy_other[r.sym]:
                    e = buy_e(7)
                    if e > f7_def: add("F7dfrO", (e if win(7) else 0) - FEE); free_at = c0 + 8
                    else: state, ssym = "S5", r.sym
                else:
                    state, ssym = "S5", slot
            else:                               # F9: act only after the bid
                es = r.b * 50
                if es > f9_sell[0] and es / r.spr < f9_sell[1]:
                    e = sell_e(9); add("F9sell", (e if win(9) and e > 0 else 0) - FEE); free_at = c0 + 10
                elif r.sym in f9_spec and r.z < -f9_spec[r.sym]:
                    if r.ua * 50 > f9_buy:
                        e = buy_e(9); add("F9buy", (e if win(9) and e > 0 else 0) - FEE); free_at = c0 + 10
                    else:
                        add("F9fail", 0.0); state, ssym = "S5", slot
            continue
        # ---- S5 buy slot on ssym ----
        if r.sym == ssym:
            if r.z < -k1:
                e = buy_e(7); add("S7buy", (e if win(7) and e > 0 else 0) - FEE); state = "FREE"; free_at = c0 + 5; continue
            if sc is not None and r.ua * 50 > sc and r.ua * 50 / r.spr < sc_cap:
                e = buy_e(9); add("S9buy", (e if win(9) and e > 0 else 0) - FEE); state = "FREE"; free_at = c0 + 7; continue
        if chase is not None and r.sym in chase_syms:
            es = r.b * 50
            if es > chase[0] and es / r.spr < chase[1]:
                e = sell_e(10); add("chase", (e if win(10) and e > 0 else 0) - 2 * FEE); state = "FREE"; free_at = c0 + 11
    net = sum(v[1] for v in acc.values())
    return (net, acc) if detail else net


def show(q, P, name=""):
    net, acc = simulate(q, P, detail=True)
    s = "  ".join(f"{k}:{v[0]}/{v[1]/1000:.1f}k" for k, v in sorted(acc.items()))
    print(f"{name:28s} net {net/1000:7.1f}k   {s}")
    return net


if __name__ == "__main__":
    q = load()
    show(q, dict(free="F7", k1=0.3), "v3-like (F7, k1=.3)")
    for k1 in (0.3, 0.5, 0.7, 0.9, 1.1):
        show(q, dict(free="F7", k1=k1, sc=15), f"F7 + SC, k1={k1}")
