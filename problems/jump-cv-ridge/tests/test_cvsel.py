import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import cvsel as C  # noqa: E402
import cvsel_exam as E  # noqa: E402


def test_manual_cv_matches_sklearn_and_exam():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 4))
    y = X[:, 0] * 0.5 + rng.normal(size=120)
    a = C.manual_cv(X[:, [0]], y)
    b = cross_val_score(LinearRegression(), X[:, [0]], y, cv=KFold(5, shuffle=True, random_state=0), scoring="r2")
    assert np.allclose(a, b)
    assert np.allclose(C.per_feature_cv(X, y), E.fold_scores(X, y))


def test_leaks_inflate_cv():
    ls = C.leak_selection(seeds=3)
    assert ls[:, 0].min() > 0.2 and ls[:, 1].max() < 0.05
    ol = C.overlap_leak(seeds=2)
    assert (ol[:, 0] > 0.3).all() and (ol[:, 1] < 0).all()


def test_true_r2_formula_by_simulation():
    rng = np.random.default_rng(5)
    X, y = C.make_xy(300, 3, 0.3, rng)
    for j in range(3):
        b = np.polyfit(X[:, j], y, 1)
        Xt, yt = C.make_xy(400_000, 3, 0.3, np.random.default_rng(6))
        mc = C.r2(yt, np.polyval(b, Xt[:, j]))
        assert abs(mc - C.true_r2_univariate(X, y, j, 0.3)) < 0.01


def test_boosting_by_hand_and_stump():
    x, y, best = C.stump_example()
    assert best[0] == 3.5 and abs(best[2] - 1) < 1e-12 and abs(best[3] - 3) < 1e-12
    h = C.boost_by_hand(x, y)
    assert np.allclose(h[3][:3], 1.125) and np.allclose(h[3][3:], 2.875)


def test_ridge_shrinks_variance_with_collinearity():
    lams, P, S = C.ridge_collinear(lams=np.array([0.001, 10.0]))
    assert S[1].max() < S[0].min() / 3
    assert np.abs(P[1] - 1).max() < 0.1
