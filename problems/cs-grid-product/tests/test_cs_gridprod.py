import subprocess
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cs_gridprod as P
import cpprun


def test_closed_forms():
    assert abs(P.fv_random_line() - 318.5) < 1e-9
    assert abs(P.fv_through_middle(13) - 13 * 2717 / 66) < 1e-9
    mx, mn = P.order_stats(100_000)
    assert abs(mx - 10.5) < 0.03 and abs(mn - 2.0) < 0.02


def test_swap_rule():
    g = [13, 8, 9, 7, 5, 2, 11, 6, 10]
    assert P.swap(g, (0, 1, 2)) == (0, 5) and g[0] == 2 and g[5] == 13


def test_strategy_beats_no_play():
    M, S, B, O = P.simulate(6000)
    assert S.mean() > 1.8 * B.mean() and abs(B.mean() - 402.8) < 20


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "cs_gridprod.cpp"))
    out = subprocess.run([str(exe), "100000"], capture_output=True, text=True, check=True).stdout
    assert abs(float(out.split("平均得分")[1].split()[0]) - 817) < 8
