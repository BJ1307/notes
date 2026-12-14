import sys
from fractions import Fraction as Fr
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import betsize as B  # noqa: E402

H = Fr(1, 2)


def test_one_and_five_dollars():
    assert B.outcomes(Fr(1), 3, 7, H) == (Fr(11, 4), Fr(7, 4), -1, Fr(3, 8))
    assert B.outcomes(Fr(5), 3, 7, H) == (Fr(75, 8), Fr(35, 8), -5, Fr(-5, 16))
    assert B.own_price(Fr(1), 3, 7) == Fr(4, 11) and B.own_price(Fr(5), 3, 7) == Fr(8, 15)


def test_price_form_and_breakeven():
    for k in range(1, 40):
        x = Fr(k, 4)
        assert B.ev_by_price(x, 3, 7, H) == B.outcomes(x, 3, 7, H)[3]
        assert (B.outcomes(x, 3, 7, H)[3] > 0) == (x < B.breakeven(3, 7, H))
    assert B.breakeven(3, 7, H) == 4


def test_dollar_by_dollar():
    assert B.dollar_by_dollar(3, 7, H, 5) == [Fr(3, 8), Fr(1, 40), Fr(-3, 20), Fr(-1, 4), Fr(-5, 16)]


def test_depth_dominates_state_by_state_and_scales():
    for k in range(1, 40):
        x = Fr(k, 4)
        shallow, deep = B.outcomes(x, 3, 7, H), B.outcomes(x, 30, 70, H)
        assert deep[1] > shallow[1] and deep[2] == shallow[2]          # 赢了赚得更多，输了亏得一样
        assert B.outcomes(10 * x, 30, 70, H)[3] == 10 * shallow[3]     # 一次齐次：池子和金额都乘 10，期望乘 10
    assert B.outcomes(Fr(1), 30, 70, H)[3] == Fr(39, 62) and B.outcomes(Fr(5), 30, 70, H)[3] == Fr(5, 2)


def test_ev_depends_only_on_final_ratio():
    import math
    def ev2(x, y, a=3, b=7, p=Fr(1, 2)):
        A, Bq = a + x, b + y
        T = A + Bq
        return p * (x * T / A) + (1 - p) * (y * T / Bq if y else 0) - x - y
    for x, y in [(Fr(1), Fr(0)), (Fr(5), Fr(0)), (Fr(5), Fr(3)), (Fr(2), Fr(1))]:
        r = (3 + x) / (7 + y)
        assert ev2(x, y) == 5 - Fr(1, 2) * (3 / r + 7 * r)
    rs = math.sqrt(3 / 7)
    assert abs(float(ev2(Fr(5), Fr(0))) + 0.3125) < 1e-12
    y = 8 / rs - 7
    A, Bq = 8, 7 + y
    T = A + Bq
    assert abs(0.5 * 5 * T / A + 0.5 * y * T / Bq - 5 - y - (5 - math.sqrt(21))) < 1e-12
