import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cs_gridprod as P


def test_closed_forms():
    assert abs(P.fv_random_line() - 318.5) < 1e-9
    assert abs(P.fv_through_middle(13) - 13 * 2717 / 66) < 1e-9
    mx, mn = P.order_stats(100_000)
    assert abs(mx - 10.5) < 0.03 and abs(mn - 2.0) < 0.02


def test_swap_rule():
    g = [13, 8, 9, 7, 5, 2, 11, 6, 10]
    assert P.swap(g, (0, 1, 2)) == (0, 5) and g[0] == 2 and g[5] == 13


def test_strategy_beats_no_play():
    M, S, B, O = P.simulate(6000)
    assert S.mean() > 1.8 * B.mean() and abs(B.mean() - 402.8) < 20


def test_simple_strategy_and_swap_stats():
    s = P.simulate_simple(4000)
    assert 650 < s.mean() < 800
    big, small, rest = P.swap_stats(20_000)
    assert abs(big - 10.5) < 0.3 and abs(small - 2) < 0.15 and rest > 7.5


def test_covariance_shortcut_and_one_round():
    from itertools import combinations, permutations
    v = range(1, 14)
    cov = np.mean([(a - 7) * (b - 7) for a, b in permutations(v, 2)])
    assert abs(cov + 14 / 12) < 1e-12
    assert abs(343 + 7 * 3 * cov - np.mean([a * b * c for a, b, c in combinations(v, 3)])) < 1e-9
