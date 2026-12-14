import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import words as W  # noqa: E402

CONDS = {"all": {}, "L1": {1: "L"}, "S1": {1: "S"}, "LL": {1: "L", 2: "L"}, "LS": {1: "L", 2: "S"},
         "SS": {1: "S", 2: "S"}, "SL": {1: "S", 2: "L"}, "L5": {5: "L"}}


def test_formulas():
    assert W.expected_words(10, F(5, 6)) == F(25, 12)
    for n in range(1, 15):
        assert W.expected_words(n, F(3, 4)) == F(3 * (n + 3), 16) == n * F(3, 4) - (n - 1) * F(9, 16)
    for name, c in CONDS.items():
        assert W.conditional(10, F(3, 4), c) == W.brute(10, F(3, 4), c)


def test_market_is_martingale_and_hedge_locks():
    tot = set()
    for s in product("LS", repeat=10):
        s = "".join(s)
        c = W.market_centres(s)
        assert c[-1] == W.count_words(s)
        tot.add(W.play_hedged(s)[2])
    assert tot == {F(39, 16)}


def test_guarantee_odds():
    from fractions import Fraction as F
    assert W.guarantee_odds(10, 3) == F(39, 16)
    for n in (1, 2, 5, 10):
        assert W.guarantee_odds(n, 2) == 1 - F(1, 3 ** n)
        assert W.guarantee_odds(n, 1) == 1 - F(1, 2 ** n)
    assert 1 < W.guarantee_odds(10, F(5, 2)) < F(39, 16)


def test_variance_and_distribution():
    from fractions import Fraction as F
    p = F(3, 4)
    for n in (2, 3, 5, 10):
        m, v = W.brute_moments(n, p)
        assert v == W.variance_formula(n, p)
        d = W.distribution(n, p)
        assert sum(d.values()) == 1 and sum(k * x for k, x in d.items()) == m
    assert W.variance_formula(10, p) == F(183, 256)
    assert W.distribution(10, p)[0] == F(1, 4 ** 10)
