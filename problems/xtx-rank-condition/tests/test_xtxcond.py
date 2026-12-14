import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Lasso

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import xtxcond as T  # noqa: E402


def test_wide_matrix_singular():
    X, G, ev, rank, v, s = T.wide_example()
    assert rank == 3 and np.sum(ev > 1e-10) == 3
    assert np.linalg.norm(X @ v) < 1e-12 and np.linalg.norm(G @ v) < 1e-12
    assert np.allclose(np.sort(ev)[-3:], np.sort(s ** 2))


def test_ols_and_pythagoras():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((30, 4)); y = rng.standard_normal(30)
    bh = np.linalg.solve(X.T @ X, X.T @ y)
    assert np.allclose(T.ols_gradient(X, y, bh), 0, atol=1e-10)
    for _ in range(5):
        assert abs(T.pythagoras_gap(X, y, rng.standard_normal(4))) < 1e-9


def test_lasso_solvers_agree_and_ridge_svd():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((80, 6)); X[:, 1] = X[:, 0] + 0.05 * rng.standard_normal(80)
    y = X @ np.array([1.0, 0, 0.5, 0, 0, -0.7]) + 0.3 * rng.standard_normal(80)
    for a in (0.01, 0.1, 0.3):
        b_cd, _ = T.lasso_cd(X, y, a)
        b_sk = Lasso(alpha=a, fit_intercept=False, max_iter=100000, tol=1e-12).fit(X, y).coef_
        assert np.allclose(b_cd, b_sk, atol=1e-6)
        assert np.allclose(T.lasso_ista(X, y, a, 20000), b_sk, atol=1e-4)
    assert np.allclose(T.ridge(X, y, 2.0), T.ridge_svd(X, y, 2.0))


def test_condition_squares_and_errors():
    rows = T.solve_errors([1e-2, 1e-4, 1e-6])
    for eps, kX, kG, ene, eqr, esv, fails in rows:
        assert abs(np.log10(kG) - 2 * np.log10(kX)) < 0.1
    assert rows[-1][3] > 100 * rows[-1][4]


def test_lasso_as_qp():
    import lassoqp as Q
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 6))
    X[:, 5] = X[:, 0] + 0.1 * rng.normal(size=60)
    y = X @ np.array([1.5, 0, -2, 0, 0.5, 0]) + rng.normal(size=60)
    for a in (0.05, 0.3):
        b, u, v = Q.lasso_split_qp(X, y, a)
        bc, _ = T.lasso_cd(X, y, a)
        assert np.abs(b - bc).max() < 1e-7 and Q.kkt_gap(X, y, b, a) < 1e-6 and np.minimum(u, v).max() < 1e-8
    gain, expect = Q.both_positive_improvement(np.array([1.0, 0.3]), np.array([0.2, 0.0]), X[:, :2], y, 0.3)
    assert abs(gain - expect) < 1e-12
