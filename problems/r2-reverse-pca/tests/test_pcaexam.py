import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import pca_exam as E  # noqa: E402
import pcademo as D  # noqa: E402


def test_matches_eigendecomposition():
    X = D.factor_data()
    comps, var, ratio, scores, mu, sd = E.pca(X, 5)
    w, V = D.eig_route(X)
    assert np.allclose(var, w)
    for k in range(5):
        assert abs(abs(comps[k] @ V[:, k]) - 1) < 1e-9
    assert abs(ratio.sum() - 1) < 1e-12
    assert np.allclose(E.transform(X, comps, mu, sd), scores)
    assert np.allclose(scores.var(0, ddof=1), var)


def test_power_iteration_and_precision():
    X = D.factor_data()
    C = np.cov(X.T)
    v, lam = E.power_iteration(C)
    w, V = np.linalg.eigh(C)
    assert abs(abs(v @ V[:, -1]) - 1) < 1e-10 and abs(lam - w[-1]) < 1e-10
    s_svd, s_eig, truth = D.precision_demo()
    assert abs(s_svd[1] / truth - 1) < 1e-3 and abs(s_eig[1] / truth - 1) > 1


def test_standardize():
    X = D.factor_data()
    Xb = X.copy()
    Xb[:, 0] *= 100
    assert abs(abs(E.pca(Xb, 1)[0][0, 0]) - 1) < 1e-3
    assert np.allclose(np.abs(E.pca(Xb, 1, standardize=True)[0]), np.abs(E.pca(X, 1, standardize=True)[0]))
