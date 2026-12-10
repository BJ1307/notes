import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import reg as R  # noqa: E402


def _data():
    X = R.design(60, 8, 0.6, 1)
    beta = np.array([1.5, -1.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0])
    return X, X @ beta + R.normals(2, 60)


def test_against_sklearn():
    from sklearn.linear_model import Lasso, Ridge
    X, y = _data()
    Z, _, _ = R.standardize(X)
    yc = y - y.mean()
    for lam in (0.5, 3.0, 20.0):
        ref = Ridge(alpha=lam, fit_intercept=False).fit(Z, yc).coef_
        assert np.allclose(R.ridge(Z, yc, lam), ref, atol=1e-10)
    for lam in (0.3, 0.1, 0.02):
        ref = Lasso(alpha=lam, fit_intercept=False, tol=1e-14, max_iter=200000).fit(Z, yc).coef_
        assert np.allclose(R.lasso_cd(Z, yc, lam), ref, atol=1e-8)
    assert np.all(R.lasso_cd(Z, yc, R.lambda_max(Z, yc) * 1.0001) == 0)


def test_orthonormal_shrinkage_and_bias_variance():
    assert np.allclose(R.soft_threshold(np.array([3.0, 0.4, -2.0]), 0.5), [2.5, 0.0, -1.5])
    Z = R.design(40, 10, 0.8, 11)
    Z = Z - Z.mean(axis=0)
    b = np.linspace(1, -1, 10) * 0.5
    lams = [0.0, 3.0, 10.0, 100.0]
    th = R.bias_variance(Z, b, 1.0, lams)
    mc = R.bias_variance_mc(Z, b, 1.0, lams, 4000, 12)
    assert np.allclose(th[:, :2], mc, rtol=0.05, atol=0.01)
    assert th[2, 2] < th[0, 2] and th[2, 2] < th[3, 2]           # 中间某个 λ 的系数 MSE 比 OLS 和过大 λ 都小


def test_correlated_and_cv():
    for seed in range(1, 9):
        X, y = R.correlated_pair(50, seed)
        Z, _, _ = R.standardize(X)
        yc = y - y.mean()
        ob, rb, lb = R.ridge(Z, yc, 0.0), R.ridge(Z, yc, 5.0), R.lasso_cd(Z, yc, 0.1)
        assert max(abs(ob)) > 2 and abs(rb[0] - rb[1]) < 0.06 and min(abs(lb)) == 0.0
    X = R.design(200, 20, 0.5, 3)
    y = X @ (np.linspace(1, -1, 20) * 0.3) + R.normals(4, 200)
    err = R.blocked_cv_ridge(X, y, [0.0, 10.0, 1e6])
    assert err[1] < err[0] and err[1] < err[2]


def test_cpp_matches():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "reg.cpp"))
    X, y = _data()
    s = f"{len(y)} {X.shape[1]}\n" + "".join(" ".join(repr(float(v)) for v in row) + f" {float(t)!r}\n" for row, t in zip(X, y))
    s += "ridge 3 0 1 10\nlasso 3 0.5 0.1 0.01\n"
    Z, _, _ = R.standardize(X)
    yc = y - y.mean()
    for ln in cpprun.run(exe, s).strip().split("\n"):
        kind, lam, *vals = ln.split()
        ref = R.ridge(Z, yc, float(lam)) if kind == "ridge" else R.lasso_cd(Z, yc, float(lam))
        assert np.allclose([float(v) for v in vals], ref, atol=1e-7)
