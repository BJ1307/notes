"""第 6 题的关键数字和结论。运行：pytest problems/portfolio-cash/tests"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import alloc as a  # noqa: E402


def test_portfolio_moments_and_sharpe_invariance():
    p1, p2 = a.port(0.25), a.port(1.0)
    assert np.isclose(p1["mean"], 0.035) and np.isclose(p1["sd"], 0.05)
    assert np.isclose(p2["mean"], 0.08) and np.isclose(p2["sd"], 0.20)
    ws = np.linspace(0.01, 3, 50)
    assert np.allclose(a.port(ws)["sharpe"], 0.3)                    # Sharpe 和 w 无关


def test_mean_variance_optimum():
    assert np.isclose(a.mv_weight(3), 0.5) and np.isclose(a.mv_weight(6), 0.25)
    ws = np.linspace(0, 2, 20001)
    for lam in [1, 3, 6]:
        assert abs(ws[np.argmax(a.utility(ws, lam))] - a.mv_weight(lam)) < 1e-3   # 和网格搜索一致
    assert a.mv_weight(1, w_max=1) == 1                               # 禁止借款：落在边界


def test_two_point_distribution_moments():
    for d in a.DISTS.values():
        if not isinstance(d, str):
            m, s = a.check_moments(d)
            assert np.isclose(m, 0.08) and np.isclose(s, 0.20)


def test_horizon_scaling_and_simulation():
    rng = np.random.default_rng(0)
    T = 9
    th = a.horizon(0.5, T)
    assert np.isclose(th["sharpe"], 0.3 * 3)
    S = a.simulate_sum(0.5, T, 200_000, rng)
    assert abs(S.mean() - th["mean"]) < 0.002 and abs(S.std() / th["sd"] - 1) < 0.01


def test_optimal_weight_independent_of_horizon():
    ws = np.linspace(0, 2, 2001)
    for T in [1, 5, 20]:
        h = a.horizon(ws, T)
        U = h["mean"] - 3 / 2 * h["var"]
        assert abs(ws[np.argmax(U)] - 0.5) < 1e-3


def test_log_optimal_depends_on_distribution():
    w = {k: a.log_optimal_weight(d) for k, d in a.DISTS.items()}
    vals = sorted(w.values())
    assert vals[0] < 0.95 and vals[-1] > 1.6                          # 同样的均值方差，最优仓位差很多
    ln = [v for k, v in w.items() if "对数正态" in k][0]
    assert abs(ln - 1.0) < 1e-3                                       # 对数正态：不允许加杠杆，卡在 1
