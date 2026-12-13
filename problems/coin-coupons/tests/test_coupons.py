import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import coupons as C  # noqa: E402
import cpprun  # noqa: E402


def test_values():
    assert C.base_value() == F(55, 2)
    assert C.best_advance() == ([2, 2, 1, 0, 0], F(29, 4))
    assert C.flexible_gain(1) == C.one_coupon_formula() == F(227, 64)
    assert C.flexible_gain(5) > C.best_advance()[1]
    assert C.infinite_gain() == F(25, 2) and C.how_many_to_buy() == 4


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "coupons.cpp"))
    out = subprocess.run([str(exe), "6"], capture_output=True, text=True, check=True).stdout.split("\n")
    assert out[0].split()[1:6] == ["2", "2", "1", "0", "0"] and abs(float(out[0].split()[6]) - 7.25) < 1e-9
    for line in out[1:7]:
        k, v = int(line.split()[1]), float(line.split()[2])
        assert abs(v - float(C.flexible_gain(k))) < 1e-6
