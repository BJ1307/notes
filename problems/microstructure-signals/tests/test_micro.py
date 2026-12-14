import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import micro as M  # noqa: E402


def test_blog_example_numbers():
    assert abs(M.book_pressure(98.75, 10, 99.00, 5) - 98.916666) < 1e-5
    theo = M.book_pressure(98.75, 1, 99.00, 5) + M.trade_impulse(-1, 9, 15, 0.25)
    assert abs(theo - 98.641666) < 1e-5 and theo < 98.75


def test_signals_predict_and_gamblers_ruin():
    sim = M.simulate(100_000, 3)
    c, p, _ = M.up_prob_by_imbalance(sim)
    assert np.max(np.abs(c - p)) < 0.05            # P(下一步向上) ≈ Qb/(Qb+Qa)
    res, beta, pred, y, idx = M.evaluate(sim)
    assert res["combined"][1] > max(res[k][1] for k in ("imbalance", "flow", "ofi"))
    ac = M.sign_autocorr(sim, 3)
    assert abs(ac[0] - 0.7) < 0.03 and abs(ac[1] - 0.49) < 0.03
    lat = M.latency_pnl(sim, pred, idx, 20, 0.5, [0, 10])
    assert lat[0][1] > 0 > lat[1][1]


def test_ofi_and_tick_rule():
    sim = M.simulate(100_000, 7)
    r = M.ofi_vs_volume(sim, 50)
    assert r["ofi"][1] > 0.85 and r["volume"][1] < r["ofi"][1] - 0.15
    depth = float(np.mean((sim["qb"] + sim["qa"]) / 2))
    assert abs(r["ofi"][0] * 2 * depth - 1) < 0.15
    acc, n, zero = M.tick_rule(sim)
    assert 0.75 < acc < 0.9 and 0.4 < zero < 0.65
