"""第 36 题：两种形式的解一致；λ ↔ t 单调一一对应；影子价格；退化情况；C++ 与 Python 一致。"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import ridge_duality as D  # noqa: E402


def test_penalized_equals_constrained_and_kkt():
    rng = np.random.default_rng(0)
    for seed in range(15):
        n, p = 40, int(rng.integers(2, 5))
        X = rng.standard_normal((n, p)) @ (np.eye(p) + 0.5 * rng.standard_normal((p, p)) / np.sqrt(p))
        y = X @ rng.standard_normal(p) + rng.standard_normal(n)
        tm = D.t_max(X, y)
        for frac in (0.95, 0.5, 0.05):
            t = frac * tm
            lam = D.lambda_for_t(X, y, t)
            bp = D.ridge(X, y, lam)
            bc = D.constrained_pgd(X, y, t, iters=60000)
            assert abs(bp @ bp - t) < 1e-8 * tm
            assert np.allclose(bp, bc, atol=1e-6 * (1 + np.abs(bp).max()))
            assert abs(D.kkt_lambda(X, y, bp) - lam) < 1e-6 * (1 + lam)
            Xc, yc = D.center(X, y)
            res = minimize(lambda b: np.sum((yc - Xc @ b) ** 2), np.zeros(p), method="SLSQP",
                           constraints=[{"type": "ineq", "fun": lambda b: t - b @ b}], options={"ftol": 1e-14, "maxiter": 500})
            assert np.allclose(res.x, bp, atol=1e-4 * (1 + np.abs(bp).max()))


def test_t_of_lambda_strictly_decreasing_and_limits():
    X, y = D.make_data(seed=1)
    lams = np.logspace(-4, 4, 200)
    ts = np.array([D.norm2_of_lambda(X, y, l) for l in lams])
    assert np.all(np.diff(ts) < 0)
    assert abs(D.norm2_of_lambda(X, y, 1e-12) - D.t_max(X, y)) < 1e-8 and ts[-1] < 1e-3 * ts[0]
    assert D.lambda_for_t(X, y, 2 * D.t_max(X, y)) == 0.0


def test_shadow_price():
    X, y = D.make_data(seed=2)
    tm = D.t_max(X, y)
    for frac in (0.3, 0.7):
        t, h = frac * tm, 1e-5 * tm
        f = lambda tt: D.rss(X, y, D.ridge(X, y, D.lambda_for_t(X, y, tt)))
        slope = (f(t + h) - f(t - h)) / (2 * h)
        assert abs(slope + D.lambda_for_t(X, y, t)) < 1e-4 * (1 + D.lambda_for_t(X, y, t))


def test_degenerate_cases():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((5, 8)); y = rng.standard_normal(5)          # p > n：OLS 不唯一
    b_mn = D.ridge(X, y, 0.0)
    Xc, yc = D.center(X, y)
    assert np.allclose(b_mn, np.linalg.pinv(Xc) @ yc)
    _, _, Vt = np.linalg.svd(Xc)
    other = b_mn + 0.3 * Vt[-1]                                           # 零空间里加一点：同样的 RSS
    assert abs(D.rss(X, y, other) - D.rss(X, y, b_mn)) < 1e-9 and other @ other > b_mn @ b_mn
    Xz = np.column_stack([np.arange(10.0), np.ones(10) * 0 + (np.arange(10) % 2)])
    yz = np.ones(10) * 3.0                                                # 中心化后 y = 0：Xᵀy = 0
    assert np.allclose(D.ridge(Xz, yz, 1.0), 0) and D.t_max(Xz, yz) < 1e-20


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "ridge_duality.cpp")
    X, y = D.make_data(seed=4)
    inp = f"{len(X)} 2\n" + "".join(f"{a:.17g} {b:.17g} {c:.17g}\n" for (a, b), c in zip(X, y)) + "2 0.8 0.2\n"
    lines = cpprun.run(exe, inp).strip().splitlines()
    assert abs(float(lines[0].split("=")[1]) - D.t_max(X, y)) < 1e-5
    for frac, line in zip((0.8, 0.2), lines[1:]):
        lam = float(line.split("lambda=")[1].split()[0])
        assert abs(lam - D.lambda_for_t(X, y, frac * D.t_max(X, y))) < 1e-4
        assert float(line.split("max_diff=")[1].split()[0]) < 1e-8
