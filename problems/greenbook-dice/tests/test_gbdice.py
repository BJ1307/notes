import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import gbdice as G  # noqa: E402


def test_values():
    assert G.continue_game() == 7 and abs(float(G.continue_game_by_steps()) - 7) < 1e-12
    assert G.continue_game((6,)) == F(21, 5)
    E, keep = G.up_to(3)
    assert E == [F(7, 2), F(17, 4), F(14, 3)] and keep == [1, 4, 5]
    E, keep = G.up_to(10)
    assert E[3] == F(89, 18) and E[4] == F(277, 54) and keep[5:] == [6] * 5
    gap = G.gap_to_six(10)
    assert all(gap[k] == F(5, 6) * gap[k - 1] for k in range(5, 10))
    assert abs(G.simulate_continue(100_000) - 7) < 0.05


def test_extensions():
    v, stop = G.pig()
    assert stop == 20 and abs(float(v) - 8.1418) < 1e-4
    assert G.pig_threshold_value(20) == G.pig_threshold_value(21) == v
    assert G.pig_threshold_value(19) < v and G.pig_threshold_value(22) < v
    a = G.continuous(10)
    assert a[1] == F(5, 8)
    for k in range(1, 9):
        b, b1 = 1 - a[k - 1], 1 - a[k]
        assert 1 / b1 - 1 / b == 1 / (2 - b)
    af = G.continuous(40, exact=False)
    assert abs(1 / (1 - af[19]) - (10 + 0.5 * __import__("math").log(20) + 1)) < 0.1
