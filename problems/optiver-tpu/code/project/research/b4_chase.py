import sys; sys.path.insert(0, "research")
from sim2 import *
q = load()
base = dict(free="F7", k1=0.5, sc=25)
show(q, base, "base F7+SC")
for lo in (30, 40, 50, 70):
    for hi in (6, 10, 16, 25, 1e9):
        show(q, dict(base, chase=(lo, hi)), f"chase LIBAI lo={lo} hi={hi}")
for lo in (40, 50, 70):
    for hi in (6, 10, 16):
        show(q, dict(base, chase=(lo, hi), chase_syms=("LIBAI", "GPUNV")), f"chase L+G lo={lo} hi={hi}")
