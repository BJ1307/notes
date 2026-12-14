import sys
from fractions import Fraction as Fr
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import doubling as D  # noqa: E402
import numpy as np  # noqa: E402


def test_closed_forms():
    assert D.take_point() == Fr(1, 4) and D.call_value(Fr(1, 4)) == -1
    grid = [Fr(k, 100) for k in range(50, 101)]
    best = max(grid, key=D.ev_double_at)
    assert best == Fr(3, 4) and D.ev_double_at(best) == Fr(1, 3) == D.value_only_we(Fr(1, 2))
    assert abs(D.solve_both() - 0.8) < 1e-12


def test_grid_and_policy():
    th = D.grid_thresholds(D.solve_grid(40))
    assert (th["take_one"], th["double_one"], th["take_both"], th["double_owner"], th["double_centered"]) == (0.25, 0.75, 0.2, 0.8, 0.8)
    evs = {x: D.policy_ev(x) for x in (0.7, 0.75, 0.8, 0.85, 0.9)}
    assert max(evs, key=evs.get) == 0.8 and abs(evs[0.8]) < 1e-9


def test_extensions():
    for N in (40, 160):
        p, V = D.solve_vs_take(0.15, N)                      # 他跟得太松：在 0.85 加倍
        assert abs(V[N // 2] - (1 - 1 / 1.7)) < 1e-8
        p, V = D.solve_vs_take(0.35, N)                      # 他跟得太紧：他弃牌的第一个格点
        assert abs(V[N // 2] - (1 / (0.65 + 1 / N) - 1)) < 1e-8
    p, V = D.solve_one_double(40)                            # 只能加倍一次：居中价值就是 4p - 2
    assert np.abs(V - np.clip(4 * p - 2, -1, 1)).max() < 1e-9
