import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import negr2 as N  # noqa: E402


def test_ols_with_intercept_never_negative_without_can_be():
    assert N.random_ols_min_r2(3000) >= -1e-12
    x, y = N.make_offset_data()
    assert N.r2(y, N.ols_fit(x, y, False)[1]) < -20
    assert 0 < N.r2(y, N.ols_fit(x, y)[1]) < 0.1


def test_ridge_unpenalized_intercept_in_zero_to_ols():
    x, y = N.make_offset_data()
    r_ols = N.r2(y, N.ols_fit(x, y)[1])
    rows = N.ridge_path(x, y, np.logspace(-2, 5, 30))
    vals = [r["r2_c"] for r in rows]
    assert all(r["ok"] for r in rows)
    assert all(0 <= v <= r_ols + 1e-12 for v in vals) and all(a >= b - 1e-12 for a, b in zip(vals, vals[1:]))
    assert rows[-1]["r2_all"] < -20


def test_extensions():
    m, th, adj, neg = N.adj_r2_null(reps=4000)
    assert abs(m - th) < 0.01 and 0.4 < neg < 0.7
    mean_, med_, th_ = N.oos_noise(60, 10, reps=300)
    assert abs(mean_ - th_) < 0.05
    XO, YO = N.make_offset_data()
    for al, a, b, c in N.lasso_r2(XO, YO, [0.01, 1, 10]):
        assert -1e-9 <= a <= 0.0232
    assert N.lasso_r2(XO, YO, [10])[0][2] < -20
