import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import trafficlight as T  # noqa: E402
import cpprun  # noqa: E402


def test_formulas():
    assert T.stop_prob("green") == F(1, 6) and T.stop_prob("red") == F(1, 2)
    assert T.mean_wait("green") == T.mean_wait("red") == F(1, 8)
    s = T.simulate(200000)
    assert abs(s["green"][0] - 1 / 6) < 0.01 and abs(s["red"][1] - 0.125) < 0.01


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "trafficlight.cpp"))
    out = subprocess.run([str(exe), "1000000"], capture_output=True, text=True, check=True).stdout.split()
    assert abs(float(out[1]) - 1 / 6) < 0.005 and abs(float(out[4]) - 0.5) < 0.005
    assert abs(float(out[2]) - 0.125) < 0.005 and abs(float(out[5]) - 0.125) < 0.005
