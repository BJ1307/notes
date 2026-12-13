import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import choc as C  # noqa: E402
import cpprun  # noqa: E402


def test_answers():
    d, t = C.distribution(2, 10, 2)
    assert F(t - d[1], t) == F(13, 95)
    d, t = C.distribution(3, 10, 3)
    assert F(d[2], t) == F(7, 145) and d == {1: 3862, 2: 196, 3: 2}
    for n in (4, 6, 9):
        assert C.distribution(3, n, 3)[0][2] == C.count_3xn(n)[0]
        assert C.distribution(2, n, 2)[1] - C.distribution(2, n, 2)[0][1] == C.count_2xn(n)


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "choc.cpp"))
    for R, Cc, k in ((2, 10, 2), (3, 10, 3), (3, 6, 3)):
        out = subprocess.run([str(exe), str(R), str(Cc), str(k)], capture_output=True, text=True, check=True).stdout.split("\n")
        got = {int(l.split()[0]): int(l.split()[1]) for l in out if l and not l.startswith("total")}
        assert got == C.distribution(R, Cc, k)[0]
