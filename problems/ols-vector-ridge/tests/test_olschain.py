import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import olschain as O  # noqa: E402


def test_example():
    assert O.ols_exact() == [F(11, 10), F(11, 10)]
    b = O.ols(O.X_EX, O.Y_EX)
    assert np.allclose(b, [1.1, 1.1]) and abs(O.rss(O.X_EX, O.Y_EX, b) - 2.7) < 1e-12
    r = O.Y_EX - O.X_EX @ b
    assert np.allclose(O.X_EX.T @ r, 0)


def test_mle():
    b, s2 = O.mle(O.X_EX, O.Y_EX)
    assert abs(s2 - 0.675) < 1e-12
    grid = [O.gaussian_loglik(O.X_EX, O.Y_EX, b, v) for v in (0.6, 0.675, 0.75)]
    assert grid[1] > grid[0] and grid[1] > grid[2]


def test_collinear_and_ridge():
    Xc = O.collinear_design()
    assert np.linalg.matrix_rank(Xc.T @ Xc) == 2
    assert np.allclose(O.min_norm(Xc, O.Y_EX), [1.1, 0.22, 0.44])
    for lam in (0.01, 1, 5, 25):
        b = O.ridge(Xc, O.Y_EX, lam)
        t = O.ridge_centered_t(lam)
        assert np.allclose(b[1:], [t, 2 * t])
    assert np.allclose(O.ridge(Xc, O.Y_EX, 1e-9), O.min_norm(Xc, O.Y_EX), atol=1e-6)
