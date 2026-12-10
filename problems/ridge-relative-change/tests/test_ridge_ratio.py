"""第 35 题：公式和直接最小化一致；只依赖 Var(x) 和 λ；量纲缩放；多变量反例和界；C++ 与 Python 一致。"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import ridge_ratio as R  # noqa: E402


def test_formula_matches_direct_minimization():
    for seed in range(5):
        x, y = R.make_xy(40, 0.5 + seed, 2.0, 0.3 + 0.1 * seed, seed, mx=3.0, my=-1.0)
        for lam in (0.1, 1.0, 5.0):
            b = R.ridge_by_minimizing(x, y, lam)
            assert abs(b - R.ols_ridge_1d(x, y, lam)[1]) < 1e-3
            v, _, _ = R.moments(x, y)
            assert abs(R.relative_change(x, y, lam) - R.rel_formula(v, lam)) < 1e-12


def test_depends_only_on_var_x_and_lambda():
    rng = np.random.default_rng(0)
    for _ in range(200):
        sx, sy = rng.uniform(0.1, 10, 2)
        rho = rng.uniform(-0.95, 0.95)
        lam = 10 ** rng.uniform(-2, 2)
        x, y = R.make_xy(60, sx, sy, rho, int(rng.integers(1e9)))
        v, _, _ = R.moments(x, y)
        r = R.relative_change(x, y, lam)
        assert -1 < r <= 0 and abs(r - R.rel_formula(v, lam)) < 1e-10


def test_dimensional_scaling():
    x, y = R.make_xy(80, 2.0, 1.0, 0.5, 3)
    base = R.relative_change(x, y, 1.0)
    assert abs(R.relative_change(x, 7.0 * y, 1.0) - base) < 1e-12          # y 换单位：不变
    assert abs(R.relative_change(10 * x, y, 100.0) - base) < 1e-12         # x 乘 10、λ 乘 100：不变
    assert abs(R.relative_change(10 * x, y, 1.0) - base) > 0.05            # 只改 x 的单位：变了


def test_rss_convention_depends_on_n():
    x, y = R.make_xy(50, 1.0, 1.0, 0.5, 4)
    v, _, n = R.moments(x, y)
    b_o, b_r = R.ols_ridge_1d(x, y, 2.0, "rss")
    assert abs(b_r / b_o - n * v / (n * v + 2.0)) < 1e-12


def test_multivariate_counterexample_and_bounds():
    C = np.array([[2.0, 1.0], [1.0, 2.0]])
    b = R.ridge_from_C(C, [1.0, 0.1], 1.0)
    assert np.allclose(b, [0.6375, 0.1875])
    b2 = R.ridge_from_C(C, [1.0, -0.1], 1.0)
    assert (b2[1] - (-0.1)) / (-0.1) < -1
    rng = np.random.default_rng(1)
    for _ in range(200):
        A = rng.standard_normal((3, 3)); C = A @ A.T + 0.1 * np.eye(3)
        bo = rng.standard_normal(3); lam = 10 ** rng.uniform(-2, 1)
        br = R.ridge_from_C(C, bo, lam)
        lo, hi = R.norm_ratio_bounds(C, lam)
        ratio = np.linalg.norm(br) / np.linalg.norm(bo)
        assert lo - 1e-12 <= ratio <= hi + 1e-12
    X = rng.standard_normal((200, 3)) @ np.array([[1, .5, 0], [0, 1, .3], [0, 0, 1.]])
    y = X @ np.array([1., -2., .5]) + rng.standard_normal(200)
    Xc = X - X.mean(0)
    assert np.allclose(R.ridge_multi(X, y, 0.7), R.ridge_from_C(Xc.T @ Xc / 200, R.ols_multi(X, y), 0.7))


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "ridge_ratio.cpp")
    x, y = R.make_xy(30, 1.5, 2.5, -0.4, 5)
    inp = "one 30\n" + "".join(f"{float(a):.17g} {float(b):.17g}\n" for a, b in zip(x, y)) + "3 0.1 1 10\n"
    lines = cpprun.run(exe, inp).strip().splitlines()
    for lam, line in zip((0.1, 1.0, 10.0), lines[1:]):
        rel = float(line.split("relative_change=")[1].split()[0])
        assert abs(rel - R.relative_change(x, y, lam)) < 1e-5
    out = cpprun.run(exe, "two 2 1 2 1 0.1 1 1\n")
    assert "(0.6375, 0.1875)" in out and "+0.8750" in out
