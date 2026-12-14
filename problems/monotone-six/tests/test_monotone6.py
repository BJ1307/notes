import sys
from fractions import Fraction as F
from itertools import permutations
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import monotone6 as M  # noqa: E402


def test_counts():
    assert M.count_wins() == 2 and M.fair_prize(2) == 359 and M.ev(150, 2) == F(-209, 360)
    assert M.count_wins(swap=True) == 17 and M.fair_prize(17) == F(703, 17)
    assert M.ev(150, 17) == F(1847, 720)
    assert M.count_wins(swap=True, adjacent=True) == 7 and M.fair_prize(7) == F(713, 7)
    assert abs(M.simulate(200000) - 1 / 360) < 0.001
    both = sum(1 for p in permutations(range(6)) if M.is_inc(p) or M.is_dec(p) or M.one_swap_to_inc(p) or M.one_swap_to_inc(p[::-1]))
    assert both == 32 and M.fair_prize(32) == F(43, 2)


def test_extensions():
    assert M.swaps_table(6) == [1, 15, 85, 225, 274, 120]
    assert M.swaps_table(6) == M.stirling1(6)[6:0:-1]
    for n in (4, 5, 6, 7):
        assert M.count_lis_at_least(n, n - 1) == (n - 1) ** 2 + 1
    both = sum(1 for p in permutations(range(6)) if M.lis(p) >= 5 or M.lis([-x for x in p]) >= 5)
    assert both == 52 and M.fair_prize(52) == F(167, 13)
    for n in (4, 5, 6, 7):
        assert M.count_wins(n, swap=True) == 2 + comb(n, 2)
