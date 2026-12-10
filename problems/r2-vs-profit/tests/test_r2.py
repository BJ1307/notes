"""第 24 题：四个机制在模拟里成立；缩放不改变 Sharpe、但改变 R²（并且符合 (2c − c²) 的公式）；C++ 与 Python 一致。"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import r2_profit as R  # noqa: E402


def test_weights_are_neutral_and_scale_free():
    rng = np.random.default_rng(0)
    p = rng.normal(size=(20, 30))
    w = R.long_short_weights(p)
    assert np.allclose(w.sum(1), 0) and np.allclose(np.abs(w).sum(1), 1)
    assert np.allclose(R.long_short_weights(7 * p + 3), w)
    assert np.allclose(R.long_short_weights(np.ones((3, 5))), 0)


def test_market_prediction_has_high_r2_but_no_neutral_pnl():
    S = R.simulate()
    N = S["y"].shape[1]
    pA = np.repeat((0.002 * S["x"])[:, None], N, 1); pB = 0.0003 * S["z"]
    pnlA, _ = R.backtest(R.long_short_weights(pA), S["y"]); pnlB, _ = R.backtest(R.long_short_weights(pB), S["y"])
    assert R.r2(pA, S["y"]) > 10 * R.r2(pB, S["y"]) > 0
    assert R.sharpe(pnlA) == 0 and R.sharpe(pnlB) > 1


def test_scaling_formula():
    S = R.simulate(seed=3); y = S["y"]; p = 0.0003 * S["z"]
    a, b = np.sum(p * y) / np.sum(y ** 2), np.sum(p * p) / np.sum(y ** 2)
    for c in [0.3, 1, 3, 10]:
        assert np.isclose(R.r2(c * p, y), 2 * c * a - c * c * b)          # R²(c) = 2c·Σpy/Σy² − c²·Σp²/Σy²


def test_turnover_and_overfit():
    fast = R.simulate(rho=0.0, idio_pred=0.0004, mkt_pred=0.0, seed=1)
    slow = R.simulate(rho=0.95, idio_pred=0.0003, mkt_pred=0.0, seed=1)
    pf, ps = 0.0004 * fast["z"], 0.0003 * slow["z"]
    nf, _ = R.backtest(R.long_short_weights(pf), fast["y"], 0.0005); ns, _ = R.backtest(R.long_short_weights(ps), slow["y"], 0.0005)
    assert R.r2(pf, fast["y"]) > R.r2(ps, slow["y"]) and R.sharpe(ns) > R.sharpe(nf)
    out = list(R.overfit_demo().values())
    assert out[1][0] > out[0][0] and out[1][1] < 0 < out[0][1] and out[0][2] > out[1][2]


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "r2_profit.cpp")
    S = R.simulate(T=200, N=40, rho=0.5, seed=5)
    for p in [0.0003 * S["z"], np.repeat(S["x"][:, None], 40, 1)]:
        fmt = lambda M: "\n".join(" ".join(f"{v:.17g}" for v in row) for row in M)
        out = [float(v) for v in cpprun.run(exe, f"200 40 0.0005\n{fmt(p)}\n{fmt(S['y'])}\n").split()]
        w = R.long_short_weights(p)
        g, to = R.backtest(w, S["y"]); n, _ = R.backtest(w, S["y"], 0.0005)
        assert np.allclose(out, [R.r2(p, S["y"]), R.daily_ic(p, S["y"]), R.sharpe(g), R.sharpe(n), to.mean()], atol=1e-10)
