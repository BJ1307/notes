"""Offline policy simulator (in-sample replay).

Facts it relies on, each measured by black-box experiments (see JOURNAL.md):
  * a quote's fields arrive on clocks c0..c0+7: seq,len,type,bid,bq,ask,aq,symbol
  * an order completing (price field) at c0+T wins the arrival race iff T < tcomp (competitor time, per race)
  * an order with any idle gap inside it counts as completing 3 clocks later
  * orders fill at the quote's price, for min(our qty, quote qty)
  * fees: $25 per order message
Policy space:
  * one optional prestaged slot (sym, side, qty=100): price fired at c0+4 -> effective T = 7
  * otherwise contiguous order committed at c0+3 (bid known) -> T = 9; if a slot is staged it must be dumped first
    (junk completion, +$25) and the contiguous order completes at T = 10
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import numpy as np
import pandas as pd
from tpulib import load_quotes, DATA

SYM = ["GPUNV", "LIBAI", "SPCE", "ZAI"]
TH = np.load(DATA / "theo.npy")


def quotes_with_races():
    q = load_quotes()
    q["si"] = q.sym.map({s: i for i, s in enumerate(SYM)})
    r = pd.read_csv(Path(__file__).resolve().parents[1] / "results/o5_races.csv")[["seq", "tcomp"]]
    q = q.merge(r, on="seq", how="left")
    q["tcomp"] = q.tcomp.fillna(99)          # no positive side: nobody races
    q["th3"] = TH[q.c0 + 3, q.si]             # theo when bid arrives (decision time)
    q["thf"] = TH[np.minimum(q.c0 + 9, len(TH) - 1), q.si]   # theo around fill time
    return q


def edge_of(r, side, T):
    th = TH[min(r.c0 + T, len(TH) - 1), r.si]
    return (th - r.ask) * min(100, r.aq) if side == "bid" else (r.bid - th) * min(100, r.bq)


def evaluate(q, slot=None, u_slot=0.5, buy_gap=None, buy_lim=0.5, u_cs=0.5, g_cb=None, cont=True, detail=False):
    """slot: (sym, side) or None.  u_slot: sell-slot fires if bid - theo > u_slot.
    Buy slot: fires if theo - bid > buy_gap, limit = theo - buy_lim (fills at ask if ask <= limit).
    Contiguous (non-slot) commit at c0+3: sell if bid - theo > u_cs; buy if theo - bid > g_cb (then needs ask < theo)."""
    if g_cb is None: g_cb = {"GPUNV": 6, "LIBAI": 14, "SPCE": 2.5, "ZAI": 1.5}
    if buy_gap is None: buy_gap = {"GPUNV": 6, "LIBAI": 14, "SPCE": 2.5, "ZAI": 1.5}
    edge = fees = 0.0
    n_fire = n_win = 0
    rows = []
    for r in q.itertuples():
        th = r.th3
        sell_u = r.bid - th
        is_slot = slot is not None and r.sym == slot[0]
        took = False
        if is_slot and slot[1] == "ask" and sell_u > u_slot:
            fees += 25; n_fire += 1; took = True
            e = edge_of(r, "ask", 7)
            if 7 < r.tcomp or e <= 0:   # tcomp only applies when the side is contested
                if 7 < r.tcomp: edge += e; n_win += 1
            rows.append((r.seq, "slot", "ask", 7, e, 7 < r.tcomp))
        elif is_slot and slot[1] == "bid" and (th - r.bid) > buy_gap[r.sym]:
            fees += 25; n_fire += 1; took = True
            lim = th - buy_lim
            if r.ask <= lim and 7 < r.tcomp:
                e = edge_of(r, "bid", 7); edge += e; n_win += 1
                rows.append((r.seq, "slot", "bid", 7, e, True))
        if took or not cont:
            continue
        T = 10 if slot is not None else 9
        extra = 25 if slot is not None else 0
        if sell_u > u_cs:
            fees += 25 + extra; n_fire += 1
            e = edge_of(r, "ask", T)
            if e > 0 and T < r.tcomp: edge += e; n_win += 1
            rows.append((r.seq, "cont", "ask", T, e, T < r.tcomp))
        elif (th - r.bid) > g_cb[r.sym]:
            fees += 25 + extra; n_fire += 1
            if r.ask < TH[r.c0 + 5, r.si]:
                e = edge_of(r, "bid", T)
                if e > 0 and T < r.tcomp: edge += e; n_win += 1
                rows.append((r.seq, "cont", "bid", T, e, T < r.tcomp))
    out = dict(edge=edge, fees=fees, net=edge - fees, orders=n_fire, wins=n_win)
    if detail: out["rows"] = pd.DataFrame(rows, columns="seq kind side T edge won".split())
    return out
