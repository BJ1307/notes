import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import boxpick as B  # noqa: E402
import cpprun  # noqa: E402


def test_parts():
    c, p = B.part1()
    assert abs(c - 0.33209) < 1e-4 and abs(sum(p) - 1) < 1e-9 and all(abs(p[k] - (k + 1) / 15) < 0.004 for k in range(5))
    assert B.part2_values() == (F(13, 3), F(19, 5))
    assert B.part3_fluid() == (21, 15, 9)
    c4, lo, _ = B.part4()
    assert abs(c4 - 67.463) < 1e-2 and lo == 75 and B.part4_oneshot()[1] == 74
    s5, s2 = B.simulate_part3(5, 3000), B.simulate_part3(2, 2000)
    assert abs(s5 - 3) < 0.15 and abs(s2 - 2) < 1e-9


def test_cpp():
    c, p = B.part1()
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "boxpick.cpp"))
    out = subprocess.run([str(exe), "100000"] + [str(x) for x in p], capture_output=True, text=True, check=True).stdout.split("\n")
    assert all(abs(float(l.split()[1]) - c) < 0.02 for l in out if l)
