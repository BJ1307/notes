"""第 27 题：增广 OLS = 公式 = SVD = sklearn；截距两种做法等价；推广（先验均值、不同惩罚）；p > n；C++ 与 Python 一致。"""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import ridge as R  # noqa: E402


def test_augmented_equals_closed_form_and_svd():
    X, y = R.make_collinear(seed=1)
    for lam in [0.01, 1.0, 50.0]:
        _, b_aug = R.ridge_via_ols(X, y, lam, fit_intercept=False)
        assert np.allclose(b_aug, R.ridge_closed(X, y, lam))
        assert np.allclose(b_aug, R.ridge_svd(X, y, lam)[0])
        Xa, ya = R.augment(X, y, lam)
        r = ya - Xa @ b_aug
        assert np.isclose(r @ r, R.objective(X, y, b_aug, lam))


def test_intercept_two_ways_and_sklearn():
    X, y = R.make_collinear(seed=2)
    y = y + 3.0
    for lam in [0.5, 5.0]:
        a0, b = R.ridge_via_ols(X, y, lam)
        c0, c = R.ridge_centered(X, y, lam)
        sk = Ridge(alpha=lam).fit(X, y)
        assert np.allclose(b, c) and np.isclose(a0, c0)
        assert np.allclose(b, sk.coef_) and np.isclose(a0, sk.intercept_)


def test_generalizations():
    X, y = R.make_collinear(seed=3)
    lam, b0, w = 2.0, np.array([0.5, 0.5, 0.5]), np.array([1.0, 4.0, 0.0])
    Xa, ya = R.augment(X, y, lam, prior=b0, weights=w)
    got = R.ols(Xa, ya)
    W = np.diag(w)
    want = np.linalg.solve(X.T @ X + lam * W, X.T @ y + lam * W @ b0)
    assert np.allclose(got, want)


def test_p_greater_than_n():
    rng = np.random.default_rng(4)
    X = rng.standard_normal((5, 20)); y = rng.standard_normal(5)
    _, b = R.ridge_via_ols(X, y, 1.0, fit_intercept=False)
    assert np.allclose(b, X.T @ np.linalg.solve(X @ X.T + np.eye(5), y))   # 对偶形式 Xᵀ(XXᵀ + λI)⁻¹y


def test_condition_number_relation():
    X, _ = R.make_collinear(rho=0.9999, seed=5)
    cx, cn, ca = R.cond_numbers(X, 0.1)
    assert np.isclose(cn, ca ** 2, rtol=1e-6) and ca < cx


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "ridge.cpp")
    X, y = R.make_collinear(n=40, p=3, seed=6)
    y = y + 1.5
    for lam in [0.3, 3.0]:
        inp = f"40 3 {lam}\n" + "\n".join(" ".join(f"{v:.17g}" for v in [*X[i], y[i]]) for i in range(40)) + "\n"
        out = [list(map(float, l.split())) for l in cpprun.run(exe, inp).strip().splitlines()]
        a0, b = R.ridge_via_ols(X, y, lam)
        assert np.allclose(out[0], [a0, *b], rtol=1e-9) and np.allclose(out[1], [a0, *b], rtol=1e-9)
        assert np.isclose(out[2][0], R.objective(X, y, b, lam, a0), rtol=1e-9)


def test_exam_python_and_cpp_and_loo():
    import extensions as X_
    import ridge_exam as RE
    rng = np.random.default_rng(5)
    Xr = rng.normal(size=(30, 3)); yr = Xr @ [1.0, -0.5, 0.2] + 2 + rng.normal(size=30)
    c0, c = R.ridge_centered(Xr, yr, 2.0)
    e0, e = RE.ridge_via_ols(Xr, yr, 2.0)
    assert abs(c0 - e0) < 1e-10 and np.allclose(c, e)
    exe = cpprun.compile_cpp(HERE.parent / "code" / "ridge_exam.cpp")
    inp = "30 3 2\n" + "\n".join(" ".join(f"{v:.17g}" for v in [*Xr[i], yr[i]]) for i in range(30)) + "\n"
    got = list(map(float, cpprun.run(exe, inp).split()))
    assert np.allclose(got, [c0, *c], atol=1e-6)
    assert np.allclose(X_.loo_closed(Xr, yr, 2.0), X_.loo_brute(Xr, yr, 2.0))
    x1 = np.array([[1.0], [2.0]]); y1 = np.array([1.0, 3.0])
    assert np.allclose(X_.loo_closed(x1, y1, 1.0), [-0.2, 2.0])
