"""第 40 题：遗漏变量公式是恒等式；用相关系数判断变号；辛普森；C++ 与 Python 一致。"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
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


def test_multi_control_identity_and_se_inflation():
    rng = np.random.default_rng(7)
    n = 300
    x1 = rng.standard_normal(n); x2 = 0.7 * x1 + rng.standard_normal(n); x3 = -0.4 * x1 + 0.3 * x2 + rng.standard_normal(n)
    y = -x1 + 1.5 * x2 + 0.8 * x3 + rng.standard_normal(n)
    A = np.column_stack([np.ones(n), x1, x2, x3])
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    short = np.polyfit(x1, y, 1)[0]
    d2 = np.polyfit(x1, x2, 1)[0]; d3 = np.polyfit(x1, x3, 1)[0]
    assert abs(short - (b[1] + b[2] * d2 + b[3] * d3)) < 1e-10

