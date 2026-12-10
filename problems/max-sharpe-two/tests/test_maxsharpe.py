"""第 30 题：闭式解 = 一般矩阵公式 = 暴力搜索 = 按金额权重真的算一遍；不许做空的情形；C++ 与 Python 一致。"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
sys.path.insert(0, str(HERE.parents[1] / "two-assets" / "code"))
import cpprun  # noqa: E402
import maxsharpe as ms  # noqa: E402
import mv_linalg as L  # noqa: E402

CASES = [(1.0, 0.5, 0.3), (1.0, 1.0, 0.0), (1.0, 1.0, 0.5), (1.0, 1.0, -0.5), (0.8, 0.3, 0.6), (0.5, 0.5, 0.9), (1.2, -0.2, -0.4)]


def test_closed_form_matrix_grid_and_ir_agree():
    for s1, s2, rho in CASES:
        c = ms.max_sharpe_two(s1, s2, rho)
        m, _ = ms.max_sharpe([s1, s2], [[1, rho], [rho, 1]])
        g, _ = ms.grid_max(s1, s2, rho)
        assert np.isclose(c, m) and abs(c - g) < 1e-8
        assert np.isclose(c ** 2, s1 ** 2 + ms.info_ratio(s1, s2, rho) ** 2)


def test_volatility_does_not_matter_via_dollar_weights():
    for s1, s2, rho in CASES[:5]:
        for sd1, sd2 in [(0.1, 0.2), (0.3, 0.05)]:
            mu = np.array([s1 * sd1, s2 * sd2])
            S = L.cov_matrix([sd1, sd2], [[1, rho], [rho, 1]])
            _, _, best = L.tangency(mu, S, 0.0)
            assert np.isclose(best, ms.max_sharpe_two(s1, s2, rho))
            w = ms.dollar_weights_two(s1, s2, rho, sd1, sd2)
            assert np.isclose(L.port_stats(w, mu, S)["sharpe"], best)


def test_long_only():
    for s1, s2, rho in CASES:
        g, _ = ms.grid_max(s1, s2, rho, long_only=True)
        assert abs(ms.long_only_two(s1, s2, rho) - g) < 1e-8
    assert np.isclose(ms.long_only_two(1.0, 0.3, 0.6), 1.0)     # S2 < ρ·S1：第二个资产没用


def test_simulation_close_to_formula():
    s1, s2, rho, sd1, sd2 = 1.0, 0.5, 0.3, 0.10, 0.20
    r, _ = ms.simulate(s1, s2, rho, sd1, sd2, years=400, seed=1)
    w = ms.dollar_weights_two(s1, s2, rho, sd1, sd2)
    p = r @ w
    assert abs(p.mean() / p.std() * np.sqrt(252) - ms.max_sharpe_two(s1, s2, rho)) < 0.12


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "maxsharpe.cpp")
    out = cpprun.run(exe, "".join(f"{a} {b} {c}\n" for a, b, c in CASES)).strip().splitlines()
    for line, (s1, s2, rho) in zip(out, CASES):
        v = list(map(float, line.split()))
        x = ms.risk_weights_two(s1, s2, rho)
        assert np.allclose(v, [ms.max_sharpe_two(s1, s2, rho), ms.info_ratio(s1, s2, rho), x[0], x[1],
                               ms.long_only_two(s1, s2, rho), ms.max_sharpe_two(s1, s2, rho)], rtol=1e-8, atol=1e-8)
