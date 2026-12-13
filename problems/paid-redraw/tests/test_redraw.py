import subprocess
import sys
from fractions import Fraction as F
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import redraw as R  # noqa: E402
import cpprun  # noqa: E402


def test_all():
    assert R.one_switch(0, 20, 5) == (5.0, 10.625)
    c, v = R.unlimited(0, 20, 5)
    assert abs(c - (20 - sqrt(200))) < 1e-12 and abs(v - c - 5) < 1e-12
    t, v = R.one_switch(60000, 160000, 8000)
    assert t == 102000 and abs(v - 118820) < 1e-6
    assert R.unlimited(60000, 160000, 8000) == (120000.0, 128000.0)
    assert R.slot_value(3) == (7, 4)
    rows, U5 = R.slot_escalating()
    assert U5 == F(72, 11) and rows[0][2] == F(11043, 1584) and rows[1][1] == F(39, 11)


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "redraw.cpp"))
    out = subprocess.run([str(exe), "0", "20", "5", "200000"], capture_output=True, text=True, check=True).stdout.split("\n")
    vals = [float(l.split()[1]) for l in out if l]
    assert max(range(5), key=lambda i: vals[i]) == 2 and abs(vals[2] - R.unlimited(0, 20, 5)[1]) < 0.05
