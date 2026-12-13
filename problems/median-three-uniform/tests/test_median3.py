import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import median3 as M  # noqa: E402
import cpprun  # noqa: E402


def test_exact():
    assert len(M.patterns()) == 13 and M.prob_median_in() == F(13, 27)
    assert M.prob_median_in(5) == F(47, 81)
    assert abs(M.simulate(100000) - 13 / 27) < 0.01


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "median3.cpp"))
    out = subprocess.run([str(exe), "400000"], capture_output=True, text=True, check=True).stdout.split("\n")
    assert out[0].split()[1] == "13/27" and abs(float(out[1].split()[1]) - 13 / 27) < 0.005
