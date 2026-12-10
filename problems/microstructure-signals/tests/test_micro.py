import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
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


def test_cpp_matches():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "micro.cpp"))
    sim = M.simulate(50_000, 11)
    f = M.features(sim)
    out = cpprun.run(exe, "sim 50000 11\n").split()
    d = dict(zip(out[0::2], out[1::2]))
    assert int(d["moves"]) == int(np.sum(np.diff(np.r_[0, sim["bid"]]) != 0))
    assert int(d["bid"]) == sim["bid"][-1] and int(d["trades"]) == int((sim["sign"] != 0).sum())
    assert abs(float(d["imbalance"]) - f["imbalance"][-1]) < 1e-9
    assert abs(float(d["flow"]) - f["flow"][-1]) < 1e-6 and abs(float(d["ofi"]) - f["ofi"][-1]) < 1e-9
    ex = cpprun.run(exe, "example\n").split()
    assert ex[7] == "98.64167"
