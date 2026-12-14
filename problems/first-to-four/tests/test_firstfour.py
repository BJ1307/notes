import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import firstfour as P  # noqa: E402


def test_values():
    d = P.length_dist()
    assert d == {4: F(1, 8), 5: F(1, 4), 6: F(5, 16), 7: F(5, 16)} and sum(d.values()) == 1
    assert P.p_last() == F(5, 16) and P.p_win_given() == F(3, 5)
    assert P.brute() == (F(5, 16), F(3, 5))
    for p in (F(1, 3), F(3, 5)):
        assert sum(P.length_dist(p).values()) == 1 and P.length_dist(p)[7] == P.p_last(p)
    assert P.p_win_given(F(3, 5)) == F(27, 35)
    assert P.win_given_first_head() == F(21, 32)


def test_extensions():
    for p in (F(1, 2), F(11, 20), F(3, 5), F(7, 10), F(1, 5)):
        d = P.length_dist(p)
        assert sum(L * q for L, q in d.items()) == P.mean_length_formula(p)
    assert P.mean_length_formula() == F(93, 16)
    assert abs(float(P.mean_length_formula(F(3, 5))) - 5.69728) < 1e-6
    from math import pi, sqrt
    assert abs(float(P.p_last(F(1, 2), 100)) - 1 / sqrt(pi * 99)) < 2e-4
    assert P.length_dist(F(1, 2), 7)[13] == P.p_last(F(1, 2), 7)
