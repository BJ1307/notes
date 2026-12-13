import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import monotone6 as M  # noqa: E402
import cpprun  # noqa: E402


def test_counts():
    assert M.count_wins() == 2 and M.fair_prize(2) == 359 and M.ev(150, 2) == F(-209, 360)
    assert M.count_wins(swap=True) == 17 and M.fair_prize(17) == F(703, 17)
    assert M.count_wins(swap=True, adjacent=True) == 7
    assert abs(M.simulate(200000) - 1 / 360) < 0.001


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "monotone6.cpp"))
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split()
    assert out[1:] == ["720", "mono", "2", "swap_any", "17", "swap_adjacent", "7"]
