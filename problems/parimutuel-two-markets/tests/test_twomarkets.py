import sys
from fractions import Fraction as Fr
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import twomarkets as T  # noqa: E402


def test_penny_dollar_hundred():
    c = Fr(1, 100)
    assert T.profits(c, c) == (Fr(57, 4300), Fr(199, 40100))
    assert T.profits(Fr(1), Fr(1)) == (Fr(3, 4), Fr(1, 5))
    assert T.profits(Fr(100), Fr(100)) == (Fr(-9600, 103), Fr(-1225, 13))
    assert T.arbitrage_exists() and not T.arbitrage_exists((6, 4), (3, 7))


def test_equal_bet_window_and_region_corner():
    for k in range(1, 400):
        s = Fr(k, 200)
        both = min(T.profits(s, s)) > 0
        assert both == (s < 2)
    x, y = Fr(30, 11), Fr(10, 3)          # 两条零收益线的交点
    assert T.profits(x, y) == (0, 0)


def test_maxmin_is_optimal_and_equals_isaacs_at_phat():
    x, y, v, ph = T.maxmin()
    pa, pb = T.profits(x, y)
    assert abs(pa - pb) < 1e-9 and abs(v - 0.46586) < 1e-4
    assert abs((3 + x) * (4 + y) - sqrt(504)) < 1e-9
    assert abs(T.marginal_price(x, 3, 7) + T.marginal_price(y, 4, 6) - 1) < 1e-9
    best = max(min(T.profits(i / 100, j / 100)) for i in range(0, 301) for j in range(0, 301))
    assert best <= v + 1e-9 and best > v - 2e-3
    assert abs(T.isaacs(ph, 3, 7) - x) < 1e-9 and abs(T.isaacs(1 - ph, 4, 6) - y) < 1e-9


def test_cpp():
    sys.path.insert(0, str(HERE.parents[2] / "shared"))
    import cpprun
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "twomarkets.cpp"))
    out = cpprun.run(exe, "0.01 0.01\n100 100\n").strip().split("\n")
    assert abs(float(out[1].split()[2]) - 57 / 4300) < 1e-6 and float(out[2].split()[4]) < -94
    x, y, v, _ = T.maxmin()
    assert f"x = {x:.6f}" in out[-1] and f"guaranteed = {v:.6f}" in out[-1]
