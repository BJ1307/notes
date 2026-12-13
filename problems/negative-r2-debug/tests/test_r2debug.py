import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import r2debug as D  # noqa: E402
from r2debug_exam import diagnose, r2  # noqa: E402


def test_decomposition_identity():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.standard_normal(300) * 2 + 1
        p = 0.4 * y + rng.standard_normal(300) * rng.uniform(0.1, 3) + rng.uniform(-2, 2)
        c, k, b2, val = D.decompose(y, p)
        assert abs(val - r2(y, p)) < 1e-10


def test_ridge_augmented_matches_closed_form():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((60, 4)); y = rng.standard_normal(60)
    rep = diagnose(X, y, X, y, lams=(0, 3.0))
    Z = (X - X.mean(0)) / X.std(0)
    b = np.linalg.solve(Z.T @ Z + 3.0 * np.eye(4), Z.T @ (y - y.mean()))
    assert abs(rep[3.0]["norm"] - np.linalg.norm(b)) < 1e-10
    assert abs(rep[0]["r2_train"] - r2(y, D.ols(X, y)[0](X))) < 1e-10


def test_scenarios_behave():
    out = {s: D.user_r2(s) for s in D.SCENARIOS}
    assert all(v[1] < -0.3 for v in out.values())
    r, nrm, r2c = D.ridge_path("ill", [0, 1, 10, 100])
    assert r.max() > 0.2 and nrm[-1] < nrm[0] / 5
    r, nrm, r2c = D.ridge_path("yshift", [0, 10, 1e4])
    assert r.max() < 0 and abs(r[-1] - r2c) < 0.05
