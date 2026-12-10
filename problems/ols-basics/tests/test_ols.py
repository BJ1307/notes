import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import ols as O  # noqa: E402


def _input(X, y, lr, steps):
    head = f"{X.shape[0]} {X.shape[1]} {lr} {steps}\n"
    return head + "".join(" ".join(repr(float(v)) for v in row) + f" {float(t)!r}\n" for row, t in zip(X, y))


def test_hand_example():
    a, b = O.fit_simple(O.X4, O.Y4)
    assert abs(a) < 1e-12 and abs(b - 1.1) < 1e-12
    X = np.column_stack([np.ones(4), O.X4])
    r = O.Y4 - X @ np.array([a, b])
    assert abs(r.sum()) < 1e-12 and abs((r * O.X4).sum()) < 1e-12   # 正规方程：残差和自变量正交
    assert abs(O.sse(np.array([a, b]), X, O.Y4) - 2.7) < 1e-12


def test_methods_agree_and_minimize():
    X, y = O.make_data(200, [1.0, 2.0, -0.5], 7)
    bn, bq = O.fit_normal(X, y), O.fit_lstsq(X, y)
    bg = O.gradient_descent(X, y, 0.1, 500)[-1]
    assert np.allclose(bn, bq, atol=1e-10) and np.allclose(bg, bq, atol=1e-8)
    rng = np.random.default_rng(0)
    for _ in range(50):                                  # 任何别的 β 损失都更大
        assert O.sse(bq + 0.05 * rng.standard_normal(3), X, y) > O.sse(bq, X, y)
    simple = O.fit_simple(X[:, 1], y)                    # 一元公式 = 两列矩阵公式
    assert np.allclose(simple, O.fit_lstsq(X[:, :2], y))


def test_outlier_and_conditioning():
    x = np.arange(1, 11.0)
    X = np.column_stack([np.ones(10), x])
    y = 1 + 0.5 * x + 0.3 * O.normals(3, 10)
    y2 = y.copy(); y2[-1] -= 8
    assert O.fit_normal(X, y2)[1] < 0.1 < 0.5 < O.lad_simple(x, y2)[1]
    cx, cxx, en, eq = O.condition_demo(10)
    assert abs(np.log10(cxx) - 2 * np.log10(cx)) < 0.1 and en > 1e4 * eq


def test_cpp_matches():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "ols.cpp"))
    X, y = O.make_data(200, [1.0, 2.0, -0.5], 7)
    out = cpprun.run(exe, _input(X, y, 0.1, 500)).split("\n")
    vals = {ln.split()[0]: np.array([float(v) for v in ln.split()[1:]]) for ln in out if ln.strip()}
    bq = O.fit_lstsq(X, y)
    for k in ("normal", "qr", "gd"):
        assert np.allclose(vals[k], bq, atol=1e-9)
    assert abs(vals["sse"][0] - O.sse(bq, X, y)) < 1e-8
