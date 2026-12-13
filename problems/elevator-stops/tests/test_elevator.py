import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import elevator as E  # noqa: E402
import cpprun  # noqa: E402


def test_answers():
    p6 = E.uniform(6)
    assert E.expected_stops(5, 2, p6) == F(27, 25) == E.brute(5, 2, p6)[1]
    p7 = E.uniform(7)
    assert E.expected_stops(4, 2, p7) == F(11, 18) == E.brute(4, 2, p7)[1]
    assert E.expected_stops(4, 2, E.uniform(7, exclude=(4,))) == F(18, 25)
    assert E.together(4, p7) == F(1, 3)


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "elevator.cpp"))
    for n, f, k in ((6, 5, 2), (7, 4, 2), (10, 7, 4)):
        out = subprocess.run([str(exe), str(n), str(f), str(k)], capture_output=True, text=True, check=True).stdout.split()
        exp = float(E.expected_stops(f, k, E.uniform(n)))
        assert abs(float(out[1]) - exp) < 1e-9 and abs(float(out[3]) - exp) < 1e-9
