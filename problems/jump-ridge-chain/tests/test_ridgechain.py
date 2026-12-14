import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import ridgechain as R  # noqa: E402


def test_closed_form_and_toy():
    X, y = R.data()
    assert np.allclose(R.ridge(X, y, 5.0), R.numeric_min(X, y, 5.0), atol=1e-6)
    x, yy = R.toy()
    assert np.isclose(R.ridge(x, yy, 1.0)[0], 4 / 3)
    assert np.allclose(R.ridge(np.column_stack([x, x]), yy, 1.0), [0.8, 0.8])
    assert np.isclose(R.ridge(2 * x, yy, 1.0)[0], 8 / 9)


def test_scale_and_duplicate_equivalences():
    X, y = R.data()
    for lam in (0.5, 5.0, 50.0):
        b, bs, half, via = R.scaled_check(X, y, lam)[:4]
        assert np.isclose(bs, via) and abs(bs) > abs(half)
        for k in (2, 3):
            parts, total, via = R.duplicate_check(X, y, lam, copies=k)[:3]
            assert np.allclose(parts, parts[0]) and np.isclose(total, via)


def test_beta0():
    X, y = R.data()
    b0 = np.array([2.0, -1.0, 0.5])
    d, s, n = R.beta0_check(X, y, 5.0, b0)
    assert np.allclose(d, s) and np.allclose(d, n, atol=1e-6)
    assert np.allclose(R.ridge(X, y, 1e10, beta0=b0), b0, atol=1e-6)
