import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import stopgame as G  # noqa: E402


def test_closed_forms_match_dp_and_simulation():
    cf = G.closed_forms()
    xs, ps = G.uniform_grid(4000)
    for rule in ("zero", "new", "keep"):
        V, C = G.grid_dp(xs, ps, rule)
        assert abs(G.game_value(xs, ps, V) - cf[rule]["value"]) < 2e-4
    for rule, t in (("zero", G.T_ZERO), ("new", 0.5), ("keep", 2.0)):
        pay, ended, draws = G.simulate(rule, t, n=100_000)
        assert abs(pay.mean() - cf[rule]["value"]) < 0.01 and abs(draws.mean() - cf[rule]["draws"]) < 0.02
    ts = np.linspace(0, 1, 1001)
    assert abs(ts[np.argmax([G.value_threshold_zero(t) for t in ts])] - G.T_ZERO) < 2e-3
    assert abs(ts[np.argmax([G.value_threshold_new(t) for t in ts])] - 0.5) < 2e-3


def test_dice_and_general_distributions():
    xs, ps = G.dice()
    V, _ = G.grid_dp(xs, ps, "zero")
    assert np.allclose(V, [3.5, 3, 3, 4, 5, 6]) and abs(G.game_value(xs, ps, V) - 49 / 12) < 1e-12
    assert abs(G.threshold_zero(stats.norm()) - 0.3722) < 1e-3
    xe, pe = G.dist_grid(stats.expon(), 4000)
    V, C = G.grid_dp(xe, pe, "new")
    assert abs(G.threshold_from(xe, V, C) - 1.0) < 0.01           # 规则 new 的门槛是均值
    xs, ps = G.uniform_grid(4000)
    V, C = G.grid_dp(xs, ps, "zero", cost=0.1)
    assert abs(G.threshold_from(xs, V, C) - G.cost_threshold_uniform(0.1)) < 1e-3


def test_extensions():
    po = G.prob_objective(n=50_000)
    assert abs(po[0.5][0] - 0.5 * np.exp(0.5)) < 0.01 and po[G.T_ZERO][1] > po[0.5][1]
    tt = G.tail_thresholds(sigmas=(0.5, 2.0))
    assert all(abs(x + b - 1) < 1e-6 for _, x, b, _ in tt)
    assert tt[2][1] < tt[0][1] < tt[3][1]          # 对数正态 σ = 0.5 低于均匀，σ = 2 高于均匀：不单调
