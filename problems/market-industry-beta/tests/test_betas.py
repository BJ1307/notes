"""第 23 题：各估计量的基本性质；不同步交易下 OLS 偏低、Dimson 不偏；正交化后的市场 beta 等于单因子 beta；C++ 与 Python 一致。"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import betas as B  # noqa: E402
import cpprun  # noqa: E402


def test_ols_beta_is_cov_over_var():
    rng = np.random.default_rng(0)
    m = rng.normal(0, 0.01, 500); r = 1.3 * m + rng.normal(0, 0.01, 500)
    assert np.isclose(B.ols_beta(r, m), np.cov(r, m)[0, 1] / np.var(m, ddof=1))


def test_orthogonalized_market_beta_equals_single_factor():
    S = B.simulate(T=300, seed=1); r, m = S["r"], S["m"]
    ind = B.industry_index(r, S["ind_of"], exclude=0)
    bm, _ = B.industry_betas(r[:, 0], m, ind)
    assert np.isclose(bm, B.ols_beta(r[:, 0], m))


def test_dimson_fixes_stale_prices():
    rng = np.random.default_rng(2)
    m = rng.normal(0, 0.01, 5000); true = 1.2 * m + rng.normal(0, 0.01, 5000)
    obs = true.copy(); obs[1:] = 0.6 * true[1:] + 0.4 * true[:-1]
    assert abs(B.ols_beta(obs, m) - 0.72) < 0.05 and abs(B.dimson_beta(obs, m) - 1.2) < 0.06


def test_winsorization_bounds_and_robustness():
    rng = np.random.default_rng(3)
    m = rng.normal(0, 0.01, 1000); r = 1.0 * m + rng.normal(0, 0.005, 1000)
    r_out = r.copy(); r_out[::100] += 0.3 * np.sign(m[::100])                # 10 个和市场同向的大异常值
    assert abs(B.slope_winsorized_beta(r_out, m) - 1.0) < abs(B.ols_beta(r_out, m) - 1.0)


def test_vasicek_and_blume():
    assert np.isclose(B.vasicek(1.6, 0.0, 1.0, 0.04), 1.6) and np.isclose(B.vasicek(1.6, 1e6, 1.0, 0.04), 1.0)
    assert np.isclose(B.blume(1.0), 1.0) and B.blume(2.0) < 2.0


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "betas.cpp")
    S = B.simulate(T=260, seed=4); r, m = S["r"], S["m"]
    cases = []
    for i in [0, 7, 33, 120, 199]:
        ind = B.industry_index(r, S["ind_of"], exclude=i)
        cases.append((r[:, i], m, ind))
    fmt = lambda v: " ".join(f"{x:.17g}" for x in v)
    inp = "".join(f"{len(a)}\n{fmt(a)}\n{fmt(b)}\n{fmt(c)}\n" for a, b, c in cases)
    out = [[float(x) for x in l.split()] for l in cpprun.run(exe, inp).splitlines()]
    for (a, b, c), got in zip(cases, out):
        bo = B.ols_beta(a, b); bm, bi = B.industry_betas(a, b, c)
        want = [bo, B.blume(bo), B.ewma_beta(a, b), B.slope_winsorized_beta(a, b), B.slope_winsorized_beta(a, b, decay=2 / 252),
                B.dimson_beta(a, b), bm, bi, B.beta_se(a, b)]
        assert np.allclose(got, want, rtol=1e-8, atol=1e-10)
