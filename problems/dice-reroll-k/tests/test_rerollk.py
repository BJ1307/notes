import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import rerollk as RK  # noqa: E402


def test_values():
    V = RK.values(6)
    assert V[1:] == [F(7, 2), F(17, 4), F(14, 3), F(89, 18), F(277, 54), F(1709, 324)]
    W = RK.values(30)
    assert all(W[k] < W[k + 1] < 6 for k in range(1, 29))
    assert all(6 - W[k + 1] == F(5, 6) * (6 - W[k]) for k in range(6, 29))


def test_keep_sets_and_holding():
    assert RK.keep_set(2) == [4, 5, 6] and RK.keep_set(3) == [5, 6] and RK.keep_set(6) == [6]
    assert RK.value_holding(3, 2) == F(17, 4)
    assert RK.value_holding(3, 0) == 3


def test_side_answers():
    assert F(sum(max(a, b) for a, b in product(range(1, 7), repeat=2)), 36) == F(161, 36)
    assert sum(max(F(x), F(5, 2)) for x in range(1, 7)) / 6 == F(23, 6)
    assert RK.values(2, 20)[2] == 13
