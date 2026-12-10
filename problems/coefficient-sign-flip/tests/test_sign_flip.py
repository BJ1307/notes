"""第 40 题：遗漏变量公式是恒等式；用相关系数判断变号；辛普森；C++ 与 Python 一致。"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import sign_flip as S  # noqa: E402


def test_ovb_identity_random():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(5, 60))
        x1 = rng.standard_normal(n) * rng.uniform(.1, 3)
        x2 = rng.uniform(-1, 1) * x1 + rng.standard_normal(n)
        y = rng.standard_normal(n) + rng.standard_normal() * x1 + rng.standard_normal() * x2
        r = S.short_long(x1, x2, y)
        assert abs(r["identity_gap"]) < 1e-9 * (1 + abs(r["b_short"]))
        r12, ry1, ry2 = S.corr_matrix(x1, x2, y)
        bs, bl, flip = S.flips_from_corr(r12, ry1, ry2)
        assert flip == (r["b_short"] * r["b1_long"] < 0)


def test_examples_flip():
    x1, x2, y = S.make_flip_data()
    r = S.short_long(x1, x2, y)
    assert r["b_short"] > 0 > r["b1_long"]
    x, g, yy = S.simpson_groups()
    r = S.short_long(x, g, yy)
    assert r["b_short"] > 0 > r["b1_long"]


def test_cpp():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "sign_flip.cpp")
    x1, x2, y = S.make_flip_data(seed=3)
    out = cpprun.run(exe, f"{len(y)}\n" + "".join(f"{a:.17g} {b:.17g} {c:.17g}\n" for a, b, c in zip(x1, x2, y)))
    r = S.short_long(x1, x2, y)
    assert abs(float(out.split("b1_short=")[1].split()[0]) - r["b_short"]) < 1e-5
    assert abs(float(out.split("b1_long=")[1].split()[0]) - r["b1_long"]) < 1e-5 and "yes" in out
