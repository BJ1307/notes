"""第 38 题：0 能取到；[0,1) 里任意值能取到；有一组 R² < 1 时到不了 1；全为 1 时能到 1；同中心时 ≤ max；C++ 一致。"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import pooled as P  # noqa: E402


def test_group_r2_exact_and_translation_invariant():
    g = P.make_group(25, 0.37, sign=-1, sx=3, sy=0.2, mx=5, my=-1, seed=4)
    assert abs(P.r2(g) - 0.37) < 1e-12 and abs(P.r2(g + [100, -50]) - 0.37) < 1e-12


def test_zero_and_any_target_attainable():
    rng = np.random.default_rng(0)
    for trial in range(60):
        r2s = rng.uniform(0, 1, 4)
        if trial % 10 == 0:
            r2s = np.ones(4)
        if trial % 10 == 1:
            r2s = np.zeros(4)
        gs = P.four_groups(tuple(r2s), sizes=tuple(rng.integers(3, 40, 4)), seed=trial)
        z = P.zero_shifts(gs)
        assert P.pooled_r2(gs, z) < 1e-20
        assert all(abs(P.r2(a) - P.r2(b)) < 1e-12 for a, b in zip(gs, P.shifted(gs, z)))
        for target in (0.25, 0.8, 0.99):
            assert abs(P.pooled_r2(gs, P.shifts_for_target(gs, target)) - target) < 1e-8


def test_upper_bound_not_attained_unless_all_one():
    gs = P.four_groups((0.2, 0.5, 0.7, 0.9), seed=1)
    vals = [P.pooled_r2(gs, P.along_line_shifts(gs, t)) for t in (1, 10, 100, 1000)]
    assert all(v < 1 for v in vals) and vals[-1] > 0.9999 and np.all(np.diff(vals) > 0)
    ones = [P.make_group(10, 1.0, sx=s, sy=s, seed=i) for i, s in enumerate((1, 2, 3, 4))]
    assert abs(P.pooled_r2(ones) - 1) < 1e-12                   # 都在 y = x 上（中心都是原点）


def test_same_center_bound():
    rng = np.random.default_rng(2)
    for t in range(100):
        gs = P.four_groups(tuple(rng.uniform(0, 1, 4)), seed=100 + t)
        pooled, mx = P.same_center_bound(gs)
        assert pooled <= mx + 1e-12


def test_cpp_matches():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "pooled.cpp")
    gs = P.four_groups(seed=3)
    inp = f"{len(gs)}\n" + "".join(f"{len(g)}\n" + "".join(f"{a:.17g} {b:.17g}\n" for a, b in g) for g in gs)
    out = cpprun.run(exe, inp)
    assert abs(float(out.split("pooled R2=")[1].split()[0]) - P.pooled_r2(gs)) < 1e-6
