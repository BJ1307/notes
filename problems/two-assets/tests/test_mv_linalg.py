"""线性代数写法：和第 6、7 题的标量公式一致；n 个资产时和数值优化一致；C++ 与 Python 一致。"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import mv_linalg as L  # noqa: E402
import twoasset as t  # noqa: E402

MU = np.array([0.06, 0.08]); SD = np.array([0.10, 0.20]); RF = 0.02


def test_two_asset_matches_scalar_formulas():
    for rho in [0.0, 0.5, 0.8, -0.3]:
        S = L.cov_matrix(SD, [[1, rho], [rho, 1]])
        w, v = L.min_variance(S)
        assert np.isclose(w[0], t.minvar_weight(rho=rho)) and np.isclose(w.sum(), 1)
        assert np.isclose(v, float(t.port(w[0], rho)["var"]))
        wt, _, best = L.tangency(MU, S, RF)
        assert np.isclose(wt[0], t.tangency_two(rho)[0])
        assert np.isclose(best, float(t.sharpe(wt[0], rho)))
        assert np.allclose(L.inv2(S), np.linalg.inv(S))


def test_one_asset_is_problem6():
    w, cash = L.mean_variance([0.08], np.array([[0.04]]), 0.02, 3)
    assert np.isclose(w[0], 0.5) and np.isclose(cash, 0.5)


def test_random_n_assets_against_numerical_optimizer():
    rng = np.random.default_rng(3)
    for n in [3, 5]:
        A = rng.normal(size=(n, n)); S = A @ A.T / n * 0.04 + np.eye(n) * 0.01
        mu = rng.uniform(0.03, 0.10, n)
        wt, _, best = L.tangency(mu, S, RF)
        neg = lambda x: -(x @ (mu - RF)) / np.sqrt(x @ S @ x)
        r = minimize(neg, np.ones(n) / n, constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}])
        assert np.isclose(-r.fun, best, rtol=1e-5)
        wm, _ = L.min_variance(S)
        r = minimize(lambda x: x @ S @ x, np.ones(n) / n, constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}], options={"ftol": 1e-15, "maxiter": 1000})
        assert np.allclose(r.x, wm, atol=1e-4)
        rc = L.risk_contributions(wt, S)
        assert np.isclose(rc.sum(), wt @ S @ wt)


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "mv_linalg.cpp")
    rng = np.random.default_rng(5)
    for n in [2, 3, 4]:
        A = rng.normal(size=(n, n)); S = A @ A.T / n * 0.04 + np.eye(n) * 0.01
        mu = rng.uniform(0.03, 0.10, n); lam = 3.0
        inp = f"{n}\n" + " ".join(f"{x:.17g}" for x in mu) + "\n" + "\n".join(" ".join(f"{x:.17g}" for x in r) for r in S) + f"\n{RF} {lam}\n"
        out = [list(map(float, l.split())) for l in cpprun.run(exe, inp).strip().splitlines()]
        wm, vm = L.min_variance(S); wt, _, best = L.tangency(mu, S, RF); wv, cash = L.mean_variance(mu, S, RF, lam)
        assert np.allclose(out[0], [*wm, vm], rtol=1e-9)
        assert np.allclose(out[1], [*wt, best], rtol=1e-9)
        assert np.allclose(out[2], [*wv, cash], rtol=1e-9, atol=1e-12)
        assert np.allclose(out[3], L.risk_contributions(wt, S), rtol=1e-8, atol=1e-14)
