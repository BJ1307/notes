import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import squaremed as S  # noqa: E402
import cpprun  # noqa: E402


def test_values_and_order():
    assert S.die_sq() == F(91, 6) and S.prod2() == F(49, 4)
    assert [S.median_pmf(3)[m] * 216 for m in range(1, 7)] == [16, 40, 52, 52, 40, 16]
    assert S.median_sq(3) == F(763, 54) and S.median_sq(5) == F(2207, 162)
    assert S.die_sq() > S.median_sq(3) > S.median_sq(5) > S.prod2()
    for k in (3, 5):                                     # E[M²] = 12.25 + Var(M)
        assert S.median_sq(k) == F(49, 4) + S.median_var(k)


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "squaremed.cpp"))
    out = subprocess.run([str(exe), "3", "5"], capture_output=True, text=True, check=True).stdout.split("\n")
    assert abs(float(out[0].split()[1]) - 91 / 6) < 1e-9 and abs(float(out[1].split()[1]) - 12.25) < 1e-9
    assert abs(float(out[2].split()[2]) - 763 / 54) < 1e-9 and abs(float(out[3].split()[2]) - 2207 / 162) < 1e-9
