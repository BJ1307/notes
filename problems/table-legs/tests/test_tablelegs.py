import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import tablelegs as L  # noqa: E402
import cpprun  # noqa: E402


def test_quarter():
    assert L.wendel(3) == F(1, 4) and L.wendel(4) == F(1, 2)
    assert abs(L.simulate(3, "circle", 100000) - 0.25) < 0.01
    assert abs(L.simulate(3, "disk", 100000) - 0.25) < 0.01


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "tablelegs.cpp"))
    out = subprocess.run([str(exe), "1000000"], capture_output=True, text=True, check=True).stdout.split()
    assert abs(float(out[1]) - 0.25) < 0.003 and abs(float(out[3]) - 0.25) < 0.003
