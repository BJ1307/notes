import subprocess
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cs_horses as H
import cpprun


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


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "cs_horses.cpp"))
    out = subprocess.run([str(exe), "200000"], capture_output=True, text=True, check=True).stdout
    assert "对手固定步长 2：你自选步长的最大胜率 0.5370" in out
