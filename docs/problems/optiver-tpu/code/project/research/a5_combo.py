import sys; sys.path.insert(0, "research")
from sim import *
import itertools
q = quotes_with_races()
base_g = {"GPUNV": 5, "LIBAI": 12, "SPCE": 2, "ZAI": 1}
best = []
for slot in [("LIBAI","ask"), ("LIBAI","bid")]:
    for u_slot, u_cs, gs in itertools.product((0.0, 0.3), (0.5, 1, 2, 4), (1.3, 1.6, 2.0, 3.0)):
        g = {k: v*gs for k, v in base_g.items()}
        r = evaluate(q, slot, u_slot=u_slot, u_cs=u_cs, g_cb=g)
        best.append(dict(slot=slot, u_slot=u_slot, u_cs=u_cs, gs=gs, **{k: round(v) for k, v in r.items()}))
df = pd.DataFrame(best).sort_values("net", ascending=False)
print(df.head(8).to_string(index=False))
