import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import median3 as M  # noqa: E402


def test_exact():
    assert len(M.patterns()) == 13 and M.prob_median_in() == F(13, 27)
    assert M.prob_median_in(5) == F(47, 81)
    assert abs(M.simulate(100000) - 13 / 27) < 0.01


def test_extensions():
    assert [M.order_stat_in(k) for k in (1, 2, 3)] == [F(7, 27), F(13, 27), F(7, 27)]
    for n in (3, 5, 7):
        assert sum(M.order_stat_in(k, n) for k in range(1, n + 1)) == F(n, 3)
        assert M.order_stat_in((n + 1) // 2, n) == M.prob_median_in(n)
    assert abs(M.normal_approx(101) - float(M.prob_median_in(101))) < 0.001
