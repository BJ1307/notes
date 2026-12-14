import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import olsprops as P  # noqa: E402


def test_monte_carlo_properties():
    ok = P.monte_carlo("全部成立", reps=3000)
    assert abs(ok["mean"] - 1) < 0.02 and abs(ok["sd"] / ok["se"] - 1) < 0.08 and abs(ok["cover"] - 0.95) < 0.02
    het = P.monte_carlo("异方差", reps=3000)
    assert abs(het["mean"] - 1) < 0.03 and het["se"] < 0.75 * het["sd"] and het["cover"] < 0.85 and het["cover_rob"] > 0.9
    om = P.monte_carlo("遗漏变量", reps=3000)
    assert abs(om["mean"] - 1.35) < 0.03


def test_gauss_markov():
    v_ols, t_ols, v_two, t_two = P.gauss_markov_check(reps=8000)
    assert abs(v_ols / t_ols - 1) < 0.06 and abs(v_two / t_two - 1) < 0.06 and t_ols < t_two


def test_collinearity_and_ridge():
    B, X = P.collinear_sim(0.99, reps=3000, beta=(1.5, 0.5))
    assert np.allclose(X.T @ X, [[100, 99], [99, 100]])
    assert abs(B[:, 0].std() / np.sqrt(1 / (100 * (1 - 0.99 ** 2))) - 1) < 0.06
    Br, _ = P.collinear_sim(0.99, reps=3000, beta=(1.5, 0.5), lam=1.0)
    d_ols = (B[:, 0] - B[:, 1]).std()
    d_r = (Br[:, 0] - Br[:, 1]).std()
    assert abs(d_r / d_ols - 0.5) < 0.03
    assert abs((Br[:, 0] - Br[:, 1]).mean() - 0.5) < 0.05   # 差的方向被缩成一半：1 → 0.5


def test_vif_and_fwl():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    X[:, 2] = X[:, 0] + 0.2 * rng.normal(size=60)
    y = X @ np.array([1.0, 2.0, 3.0]) + rng.normal(size=60)
    full = np.linalg.lstsq(X, y, rcond=None)[0]
    for j in range(3):
        assert abs(P.fwl_coef(X, y, j) - full[j]) < 1e-10
    v = P.vif(X)
    assert v[1] < 1.3 and v[0] > 10 and v[2] > 10
