import sys; sys.path.insert(0, "research")
from sim import *
q = quotes_with_races()
q["th0"] = TH[q.c0, q.si]
q["mis"] = (q.bid + q.ask)/2 - q.th0          # mid - theo
q["sell_pos"] = q.bid > q.th0; q["buy_pos"] = q.ask < q.th0
for s in SYM:
    d = q[q.sym == s].copy()
    d["mis_prev"] = d.mis.shift(); d["dt"] = d.c0.diff()
    d["spr"] = d.ask - d.bid; d["spr_prev"] = d.spr.shift()
    print(f"{s}: corr(mis, prev mis)={d.mis.corr(d.mis_prev):+.3f}  corr(spread, prev spread)={d.spr.corr(d.spr_prev):+.3f}"
          f"  interarrival mean {d.dt.mean():.1f} std {d.dt.std():.1f} (exponential would have std≈mean)"
          f"  corr(|mis|, dt)={d.mis.abs().corr(d.dt):+.3f}  corr(bq, aq)={d.bq.corr(d.aq):+.3f}")
# does time since a symbol's last quote, or theo drift since then, predict which symbol comes next?
q["gap_all"] = q.c0.diff()
print("\nall-quote interarrival:", q.gap_all.describe().round(1).to_dict())
print("interarrival value counts (top):", q.gap_all.value_counts().head(12).to_dict())
