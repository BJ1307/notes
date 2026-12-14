import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import r2corr as R  # noqa: E402
import r2corr_exam as E  # noqa: E402


def test_r2_equals_r_squared_only_with_intercept():
    d = R.r2_equals_r()
    assert np.abs(d[:, 0]).max() < 1e-12
    assert np.abs(d[:, 1]).min() > 0.1


def test_ols_fit_maximizes_correlation():
    o = R.multi_ols_max_corr(trials=3000)
    assert abs(o["corr_ols"] ** 2 - o["r2"]) < 1e-12
    assert o["best_random"] <= o["corr_ols"] + 1e-12


def test_recalibrated_r2_is_corr_squared():
    rng = np.random.default_rng(1)
    s = rng.normal(size=1000)
    y = 0.3 * s + rng.normal(size=1000)
    for p in (0.9 * s, 0.3 * s + 2, -5 * s + 1):
        rep = E.report(y, p)
        assert abs(rep["R2 after a+b*p"] - rep["corr^2"]) < 1e-12


def test_bias_identity_and_scaling_cases():
    b = R.bias_case()
    assert b["corr"] > 0.999 and b["pnl"] < 0
    assert abs(b["pnl"] - (b["n_cov"] + b["n_means"])) < 1e-12
    cs = R.cross_section(n_days=50, n_stocks=20)
    assert np.ptp([v["pnl"] for v in cs.values()]) < 1e-12
    cc = R.cost_case(n=5000)
    best = max(cc, key=lambda k: cc[k]["pnl_bp"])
    assert best == 1.0 and cc[10.0]["pnl_bp"] < 0
