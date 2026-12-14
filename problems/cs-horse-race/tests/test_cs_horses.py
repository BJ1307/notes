import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cs_horses as H


def test_moments_and_h2h():
    for k in (1, 2, 3):
        assert abs(H.moments(k)[0] - 16) < 1e-9
    assert abs(H.moments(3)[1] ** 2 - 48) < 1e-6           # 4 × 0.75 / 0.25²
    w, t, l = H.head_to_head(3, 1)
    assert abs(w - 0.5287) < 1e-4 and abs(t - 0.055) < 1e-3
    assert abs(H.strictly_first(3, [1, 2]) - 0.3999) < 1e-4


def test_dp():
    V, pol = H.solve(1)
    assert abs(V[0, 0] - 0.6366) < 1e-4
    assert all(pol[x, y] == 1 for x in (2, 5, 8, 11) for y in range(12))   # 剩余距离 ≡ 1 (mod 3) 时走 1 步
    assert abs(H.simulate_policy(pol, 1, 60000) - V[0, 0]) < 0.01


def test_small_examples():
    assert abs(H.fixed_value(0, 2, 3, 1, goal=3) - 0.0625 / 0.8125) < 1e-12
    assert abs(H.fixed_value(0, 2, 1, 1, goal=3) - 0.2 ** 3) < 1e-12
    for opp in (2, 3):
        V, pol = H.solve(opp)
        assert all(pol[x, y] == 1 for x in (2, 5, 8, 11) for y in range(12))
