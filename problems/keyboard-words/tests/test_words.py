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
