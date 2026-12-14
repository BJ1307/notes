import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import squaremed as S  # noqa: E402


def test_values_and_order():
    assert S.die_sq() == F(91, 6) and S.prod2() == F(49, 4)
    assert [S.median_pmf(3)[m] * 216 for m in range(1, 7)] == [16, 40, 52, 52, 40, 16]
    assert [S.median_pmf(5)[m] * 7776 for m in range(1, 7)] == [276, 1356, 2256, 2256, 1356, 276]
    assert S.median_sq(3) == F(763, 54) and S.median_sq(5) == F(2207, 162)
    assert S.die_sq() > S.median_sq(3) > S.median_sq(5) > S.prod2()
    for k in (3, 5):                                     # E[M²] = 12.25 + Var(M)
        assert S.median_sq(k) == F(49, 4) + S.median_var(k)
    m, v = S.payoff_moments("med3")
    assert m == F(763, 54)


def test_extensions():
    vals = [S.median_sq(k) for k in (1, 3, 5, 9, 25, 51, 101)]
    assert all(a > b for a, b in zip(vals, vals[1:])) and all(v > F(25, 2) for v in vals)
    assert abs(float(S.median_sq(101)) - 12.5) < 0.002 and S.median_limit() == F(25, 2)
    assert S.corr_product(0) == F(49, 4) and S.corr_product(1) == F(91, 6)
    for r in (F(1, 4), F(1, 2)):
        assert S.corr_product(r) == F(49, 4) + r * F(35, 12)
