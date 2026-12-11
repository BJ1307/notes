import sys; sys.path.insert(0, "tools"); sys.path.insert(0, "research")
from tpulib import *
from gen_v2 import gen
progs = {
  "v2 full": gen(),
  "v2 no free shot": gen(FREE_SHOT=False),
  "v2 no crossing": gen(CROSS=False),
  "v2 U x0.6": gen(UMULT=0.6),
  "v2 U x1.5": gen(UMULT=1.5),
  "v2 X x0.7": gen(XMULT=0.7),
  "v2 X x1.4": gen(XMULT=1.4),
}
res = run_many(progs)
for k, r in res.items(): print(f"{k:18s}", r)
open("strategies/v2.tpu", "w").write(progs["v2 full"])
