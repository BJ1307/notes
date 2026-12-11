import sys; sys.path.insert(0, "tools"); sys.path.insert(0, "research")
from tpulib import *
import gen_v4, importlib
def sweep(cfgs, base=None):
    base = dict(FBAUTO=True, FB=10, Q=100000) | (base or {})
    res = run_many({k: gen_v4.gen(**(base | v)) for k, v in cfgs.items()})
    for k, r in sorted(res.items(), key=lambda kv: -kv[1].net): print(f"{k:28s} {r}")
    return res
if __name__ == "__main__":
    K2 = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0)
    sweep({
        "v3 (SC=0, CHASE=0)": dict(SC=False, CHASE=False),
        "SC only": dict(CHASE=False),
        "SC only K2": dict(CHASE=False, KAPPAS=K2),
        "CHASE only": dict(SC=False),
        "SC+CHASE": dict(),
        "SC+CHASE K2": dict(KAPPAS=K2),
        "SC+CHASE bidfirst": dict(SIDES=("bid", "ask")),
    })
