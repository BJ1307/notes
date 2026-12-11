import sys; sys.path.insert(0, "research")
from sim import *
q = quotes_with_races()
print("no slot, contiguous only:")
for u in (0.3, 0.5, 1, 2):
    for gscale in (1.0, 1.3, 1.6):
        g = {k: v*gscale for k, v in {"GPUNV": 5, "LIBAI": 12, "SPCE": 2, "ZAI": 1}.items()}
        print(f"  u_cs={u:<4} g_cb x{gscale}: ", {k: round(v) for k, v in evaluate(q, None, u_cs=u, g_cb=g).items()})
print("\nslot only (no contiguous):")
for slot in [("LIBAI","ask"), ("LIBAI","bid"), ("GPUNV","ask"), ("GPUNV","bid")]:
    best = max((evaluate(q, slot, u_slot=u, cont=False) | {"u": u} for u in (0.2, 0.5, 1, 2, 3)), key=lambda d: d["net"])
    print(" ", slot, {k: round(v) for k, v in best.items()})
