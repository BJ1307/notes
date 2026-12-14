import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import socks as S  # noqa: E402


def test_all_three():
    assert len(S.layouts()) == 21
    assert S.blind_guarantee() == 4
    assert all(S.expected_pairs(x) == S.formula_pairs(x) == F(x * (x - 1), 10) for x in range(7))
    assert S.identify_minimax() == 4
    assert S.one_each_then() == 5


def test_extensions():
    assert [S.identify_n(n) for n in (2, 3, 4)] == [2, 4, 6]
    assert len(S.layouts_n(3)) == 21
    assert S.first_pair_mean(3) == F(16, 5)
    d = S.pair_count_dist(4)
    assert d == {1: F(4, 5), 2: F(1, 5)}
    for n in (3, 4):
        for x in range(2 * n + 1):
            dist = S.pair_count_dist(x, n)
            assert sum(k * v for k, v in dist.items()) == F(x * (x - 1), 2 * (2 * n - 1))
