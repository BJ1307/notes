import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import circlepass as C  # noqa: E402


def test_mean_var():
    for n in (5, 8, 11):
        assert C.brute(n) == (C.expected_empty(n), C.variance_empty(n))
    d = C.distribution(100)
    m = sum(k * p for k, p in d.items())
    assert sum(d.values()) == 1 and m == 25 and sum(k * k * p for k, p in d.items()) - m * m == F(100, 16)


def test_extensions():
    for n in (5, 8, 11):
        for p in (F(1, 2), F(1, 3), F(1, 5)):
            assert C.brute_p(n, p) == C.formula_p(n, p)
    assert C.empty_prob_rounds(1) == F(1, 4) and C.empty_prob_rounds(2) == F(9, 32)
    assert C.empty_prob_rounds(3) == F(1225, 4096)
    assert abs(C.simulate_rounds(2, 100, 2000) / 100 - 9 / 32) < 0.01
