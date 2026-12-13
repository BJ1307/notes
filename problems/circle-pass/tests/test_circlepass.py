import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import circlepass as C  # noqa: E402
import cpprun  # noqa: E402


def test_exact():
    for n in (5, 8, 11):
        m, v = C.brute(n)
        assert m == C.expected_empty(n) and v == C.variance_empty(n)
    d = C.distribution(100)
    assert sum(d.values()) == 1
    m = sum(k * p for k, p in d.items())
    assert m == 25 and sum(k * k * p for k, p in d.items()) - m * m == F(100, 16)
    d11 = C.distribution(11)
    assert sum(k * p for k, p in d11.items()) == C.brute(11)[0]


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "circlepass.cpp"))
    out = subprocess.run([str(exe), "100", "200000"], capture_output=True, text=True, check=True).stdout.split()
    assert abs(float(out[0]) - 25) < 0.05 and abs(float(out[1]) - 6.25) < 0.15
