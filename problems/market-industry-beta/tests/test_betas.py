"""第 23 题：各估计量的基本性质；不同步交易下 OLS 偏低、Dimson 不偏；正交化后的市场 beta 等于单因子 beta。"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import betas as B  # noqa: E402
import extensions as X  # noqa: E402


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


def test_extensions():
    ols_mse, sh_mse, w = X.shrink_mse(0.2, 0.1)
    assert abs(w - 0.2) < 1e-12 and abs(sh_mse - 0.008) < 1e-12
    a, b = X.shrink_mse_sim(0.2, 0.1)
    assert abs(a - 0.04) < 0.001 and abs(b - 0.008) < 0.0003
    S = B.simulate()
    r, m = S["r"][:, 0], S["m"]
    assert abs(X.rho_sigma_beta(r, m) - B.ols_beta(r, m)) < 1e-12
    rng = np.random.default_rng(1)
    mm = rng.normal(0, 0.01, 200_000); true = 1.2 * mm + rng.normal(0, 0.005, 200_000)
    obs = 0.6 * true + 0.4 * np.concatenate([[0.0], true[:-1]])
    for k in (1, 3, 5):
        assert abs(X.multi_day_beta(obs, mm, k) / 1.2 - (1 - 0.4 / k)) < 0.02
