import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import ridgescale as R  # noqa: E402
from ridge_cv_exam import purged_walk_forward  # noqa: E402


def test_duplicates_equivalent_to_smaller_lambda():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 3)); y = X @ np.array([1.0, -1, 0.5]) + rng.standard_normal(100)
    d = 7
    a1, b1 = R.ridge(X, y, 2.0)
    a2, b2 = R.ridge(np.repeat(X, d, axis=1), y, 2.0 * d)
    assert np.allclose(b1, b2.reshape(3, d).sum(1)) and np.allclose(b2.reshape(3, d), b2.reshape(3, d)[:, :1])


def test_target_scaling_invariance():
    b0, b1, b2, a0, a1, a2 = R.rescale_check()
    assert np.allclose(b1, 0.01 * b0) and np.allclose(b2, 0.01 * b0) and np.isclose(a2, 0.5 + 0.01 * a0)
    l0, lsame, lscaled = R.lasso_scale_check()
    assert np.allclose(lscaled, 0.01 * l0, atol=1e-6) and not np.allclose(lsame, 0.01 * l0, atol=1e-4)


def test_purged_splits_have_no_overlap():
    for tr, te in purged_walk_forward(1000, 21, 5):
        assert tr.max() + 21 < te.min()


def test_bayes_ratio_limits():
    assert R.bayes_ratio(0.0, 21) == 21
    assert abs(R.bayes_ratio(1.0, 21) - 1 / 21) < 1e-12
