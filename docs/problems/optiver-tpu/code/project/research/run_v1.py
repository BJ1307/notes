import sys; sys.path.insert(0, "tools"); sys.path.insert(0, "research")
from tpulib import *
from gen_v1 import gen
progs = {}
for U in (0.0, 0.3, 0.6, 1.0):
    progs[("U", U, "noX")] = gen(U=U, UX=1e9)
for UX, QX in ((0.5, 25), (1.0, 40), (2.0, 60), (3.0, 100)):
    progs[("U", 0.3, UX, QX)] = gen(U=0.3, UX=UX, QX=QX)
res = run_many(progs)
for k, r in res.items(): print(k, r)
