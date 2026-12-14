import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import buildrace as R


def test_values_and_closed_form():
    for H in (8, 12, 20):
        assert abs(R.value(H) - (1 - 1 / (H - 2))) < 1e-9
        for d in range(2, H - 1):
            _, v, x, y = R.policy(H, (d, 0, 15, 0, 15))
            assert abs(v - R.x_value_closed(H, d)) < 1e-9
    w, dr, l, _ = R.path_outcomes(12)
    assert abs(w - 0.9) < 1e-9 and abs(dr - 0.1) < 1e-9 and l < 1e-12
    assert R.fastest(25)[0] == 3 and R.fastest(40)[0] == 4


def test_epsilon_strategy_and_undo_reading():
    eps = 0.05
    assert abs(R.win_vs_stationary(eps, 0) - (1 - eps)) < 1e-12
    assert min(R.win_vs_stationary(eps, q / 100) for q in range(101)) >= 1 - eps - 1e-12
    assert R.value(10, undo=True) == 0


def test_opponent_target():
    vals = {}
    for T in (25, 30, 35, 40, 45, 50):
        R.T2 = T
        vals[T] = R.value(12)
    R.T2 = 40
    assert vals[25] == 0 and vals[30] == 0
    assert abs(vals[35] - 0.9) < 1e-9 and abs(vals[40] - 0.9) < 1e-9
    assert abs(vals[45] - 1) < 1e-9 and abs(vals[50] - 1) < 1e-9
