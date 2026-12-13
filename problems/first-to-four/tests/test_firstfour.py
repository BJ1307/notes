import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import firstfour as P  # noqa: E402
import cpprun  # noqa: E402


def test_values():
    d = P.length_dist()
    assert d == {4: F(1, 8), 5: F(1, 4), 6: F(5, 16), 7: F(5, 16)} and sum(d.values()) == 1
    assert P.p_last() == F(5, 16) and P.p_win_given() == F(3, 5)
    assert P.brute() == (F(5, 16), F(3, 5))
    for p in (F(1, 3), F(3, 5)):
        assert sum(P.length_dist(p).values()) == 1 and P.length_dist(p)[7] == P.p_last(p)


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "firstfour.cpp"))
    a, b = map(float, subprocess.run([str(exe), "0.5", "1000000"], capture_output=True, text=True, check=True).stdout.split())
    assert abs(a - 5 / 16) < 0.003 and abs(b - 0.6) < 0.01
