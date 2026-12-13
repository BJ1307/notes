import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import paint as P  # noqa: E402
import cpprun  # noqa: E402


def test_eight_and_twentyone():
    assert P.guaranteed_hit(8) == [(2, 2, 2, 2)]
    assert sorted(P.guaranteed_miss(8)) == [(4, 4), (8,)]
    assert P.min_positive(8) == (F(1, 4), (5, 3))
    assert P.p_hit((7, 1)) == F(1, 4) + F(1, 1024)
    assert P.best(21) == (F(2, 3) + F(1, 3 ** 10), (10, 10, 1))


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "paint.cpp"))
    out8 = subprocess.run([str(exe), "8"], capture_output=True, text=True, check=True).stdout.split("\n")
    assert out8[0].split()[2:] == ["2", "2", "2", "2"] and out8[1].split()[2:] == ["5", "3"]
    out21 = subprocess.run([str(exe), "21"], capture_output=True, text=True, check=True).stdout.split("\n")
    assert out21[0].split()[2:] == ["10", "10", "1"]
