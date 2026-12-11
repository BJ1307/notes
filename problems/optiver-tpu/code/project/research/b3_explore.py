import sys; sys.path.insert(0, "research")
from sim2 import *
import itertools
q = load()
print("--- F7 + SC: thresholds")
for k1, sc, cap in itertools.product((0.4, 0.5, 0.6), (5, 15, 25), (40, 60, 1e9)):
    show(q, dict(free="F7", k1=k1, sc=sc, sc_cap=cap), f"F7 SC k1={k1} sc={sc} cap={cap}")
print("--- F9 variants")
for k1 in (0.5, 0.7):
    for spec in ({}, {"LIBAI": 0.3}, {"LIBAI": 0.0}, {"LIBAI": 0.3, "GPUNV": 0.3}, {"LIBAI": 0.0, "GPUNV": 0.0}, {"LIBAI": 0.5, "GPUNV": 0.6}):
        for hi in (40, 1e9):
            show(q, dict(free="F9", k1=k1, sc=15, f9_spec=spec, f9_sell=(25, hi)), f"F9 k1={k1} spec={spec} hi={hi}")
