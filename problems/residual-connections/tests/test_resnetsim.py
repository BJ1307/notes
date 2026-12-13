import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import resblock_exam as E  # noqa: E402
import resnetsim as R  # noqa: E402


def test_backward_matches_finite_differences():
    X, y = R.make_data(40)
    for residual in (False, True):
        P = R.init(8, 12, 6, residual, seed=3)
        P["b"] = [np.random.default_rng(l).normal(0, 0.1, 12) for l in range(6)]
        out, hs = R.forward(P, X)
        g, _ = R.backward(P, X, hs, (out - y) / len(X))
        eps = 1e-6
        for arr, garr, idx in [(P["W"][1], g["W"][1], (2, 5)), (P["b"][4], g["b"][4], (7,)),
                               (P["Win"], g["Win"], (3, 1)), (P["wout"], g["wout"], (0,))]:
            old = arr[idx]
            arr[idx] = old + eps
            lp = R.loss(P, X, y)
            arr[idx] = old - eps
            lm = R.loss(P, X, y)
            arr[idx] = old
            assert abs(garr[idx] - (lp - lm) / (2 * eps)) < 1e-7


def test_exam_code_matches_module():
    rng = np.random.default_rng(0)
    for residual in (False, True):
        P = R.init(8, 10, 5, residual, seed=1)
        X = rng.normal(0, 1, (7, 8))
        _, hs = R.forward(P, X)
        _, dhs = R.backward(P, X, hs, np.ones(7))
        hs2 = E.forward(X @ P["Win"], P["W"], residual)
        assert all(np.allclose(a, b) for a, b in zip(hs, hs2))
        g_top = np.outer(np.ones(7), P["wout"]) * (hs[-1] > 0)
        g0, grads = E.backward(hs2, P["W"], g_top, residual)
        assert np.allclose(g0, dhs[0])


def test_path_decomposition_sums_to_gradient():
    X, y = R.make_data(30)
    P = R.init(8, 10, 7, True, seed=2, branch_var=0.5)
    _, hs = R.forward(P, X)
    _, dhs = R.backward(P, X, hs, np.ones(len(X)))
    # rebuild the full gradient from the k-branch pieces
    L, n, w = 7, len(X), 10
    G = np.zeros((L + 1, n, w))
    G[0] = np.outer(np.ones(n), P["wout"]) * (hs[-1] > 0)
    for l in range(L - 1, -1, -1):
        G[1:] = G[1:] + np.einsum("knw,vw->knv", G[:-1], P["W"][l]) * (hs[l] > 0)
    assert np.allclose(G.sum(0), dhs[0])
    c, tot = R.path_contributions(P, X)
    assert len(c) == L + 1 and tot > 0


def test_random_product_formula():
    for L, s2 in [(5, 0.5), (20, 0.05)]:
        sim = R.random_product_norm(L, s2, d=150, trials=40)
        assert abs(sim / (1 + s2) ** L - 1) < 0.15
        sim = R.random_product_norm(L, s2, d=150, trials=40, residual=False)
        assert abs(sim / s2 ** L - 1) < 0.25
    assert abs((1 + 1 / 64) ** 64 - math.e) < 0.03
