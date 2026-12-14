"""第 37 题：相关系数为 0；Δŷ = γ z̃；R² 的增量；正交、线性组合、无截距、样本外；C++ 与 Python 一致。"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import added_pred as A  # noqa: E402


def test_zero_correlation_many_random_problems():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n, k = int(rng.integers(5, 40)), int(rng.integers(1, 4))
        X = rng.standard_normal((n, k)) * rng.uniform(0.1, 5, k) + rng.uniform(-5, 5, k)
        z = X @ rng.standard_normal(k) + rng.uniform(0.1, 2) * rng.standard_normal(n) + rng.uniform(-3, 3)
        y = rng.standard_normal(n) * 3 + X @ rng.standard_normal(k) + rng.standard_normal() * z
        r = A.add_predictor(X, z, y)
        assert r["corr"] is not None and abs(r["corr"]) < 1e-9
        assert np.allclose(r["delta"], r["gamma"] * r["z_tilde"], atol=1e-9 * (1 + np.abs(y).max()))
        assert abs(r["gamma"] - r["coef_new"][-1]) < 1e-8 * (1 + abs(r["gamma"]))
        dr2 = A.r2(y, r["y_new"]) - A.r2(y, r["y_old"])
        assert abs(dr2 - r["delta"] @ r["delta"] / np.sum((y - y.mean()) ** 2)) < 1e-9


def test_orthogonal_and_linear_combination_cases():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((50, 2)); y = X @ [1, 2] + rng.standard_normal(50)
    Xc = X - X.mean(0)
    w = rng.standard_normal(50); w -= w.mean()
    w -= Xc @ np.linalg.lstsq(Xc, w, rcond=None)[0]                 # 和旧自变量、截距都垂直
    r = A.add_predictor(X, w, y)
    assert abs(r["corr"]) < 1e-10 and np.allclose(r["coef_new"][:3], r["coef_old"])
    assert abs(r["gamma"] - (w @ y) / (w @ w)) < 1e-10
    r2 = A.add_predictor(X, 3 * X[:, 0] - X[:, 1] + 7, y)          # 线性组合：Δŷ = 0，相关系数无定义
    assert r2["corr"] is None and np.allclose(r2["delta"], 0, atol=1e-9)


def test_no_intercept_and_out_of_sample():
    X, z, y = A.no_intercept_example()
    assert abs(A.add_predictor(X, z, y, intercept=False)["corr"]) > 0.5
    oos = A.out_of_sample_corrs(reps=300)
    assert np.std(oos) > 0.05


def test_several_new_predictors_and_wls():
    rng = np.random.default_rng(11)
    n = 80
    X = rng.standard_normal((n, 2)); Z = X @ rng.standard_normal((2, 2)) + rng.standard_normal((n, 2))
    y = 1 + X @ [1.0, -1.0] + Z @ [0.5, 0.8] + rng.standard_normal(n)
    A0 = np.column_stack([np.ones(n), X]); A1 = np.column_stack([A0, Z])
    yo = A0 @ np.linalg.lstsq(A0, y, rcond=None)[0]; yn = A1 @ np.linalg.lstsq(A1, y, rcond=None)[0]
    assert abs(np.corrcoef(yo, yn - yo)[0, 1]) < 1e-10
    w = rng.uniform(0.2, 3.0, n); sw = np.sqrt(w)
    z = Z[:, 0]; B1 = np.column_stack([A0, z])
    yo = A0 @ np.linalg.lstsq(A0 * sw[:, None], y * sw, rcond=None)[0]
    yn = B1 @ np.linalg.lstsq(B1 * sw[:, None], y * sw, rcond=None)[0]
    d = yn - yo
    wm = lambda a: np.sum(w * a) / np.sum(w)
    wcov = wm((yo - wm(yo)) * (d - wm(d)))
    assert abs(wcov) < 1e-10 and abs(np.corrcoef(yo, d)[0, 1]) > 1e-3

