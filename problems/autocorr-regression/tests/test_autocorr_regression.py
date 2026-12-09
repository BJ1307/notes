"""第 8 题 A、B 的关键公式和数字。运行：pytest problems/autocorr-regression/tests"""
import sys
from pathlib import Path

import numpy as np
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import acvar as A  # noqa: E402
import regress as R  # noqa: E402


def test_two_day_formula():
    assert np.isclose(A.es2_ratio(A.ar1_acf(2, 0.3)), 0.7)            # σ²(1 − ρ)


def test_es2_formula_matches_simulation():
    rng = np.random.default_rng(0)
    for n, rho in [(3, 0.5), (10, 0.8), (30, 0.3), (5, -0.5)]:
        sim = A.ar1(100_000, n, rho, rng).var(axis=1, ddof=1).mean()
        assert abs(sim - A.es2_ratio(A.ar1_acf(n, rho))) < 0.01


def test_var_mean_factor_and_limit():
    rng = np.random.default_rng(1)
    R_ = A.ar1(100_000, 20, 0.5, rng)
    assert abs(20 * R_.mean(1).var() - A.var_mean_factor(A.ar1_acf(20, 0.5))) < 0.05
    rho = 0.5
    assert abs(A.weighted_acf_sum(A.ar1_acf(5000, rho)) - rho / (1 - rho)) < 0.01


def test_known_mean_unbiased_even_with_autocorrelation():
    est = A.estimators(A.ar1(100_000, 10, 0.9, np.random.default_rng(2)), 0.0)
    assert abs(est["true_mu"].mean() - 1) < 0.01


def test_positive_lag1_can_still_bias_upward():
    acf = np.array([1, 0.1, -0.4])
    assert np.all(np.linalg.eigvalsh(np.array([[1, .1, -.4], [.1, 1, .1], [-.4, .1, 1]])) > 0)
    assert A.es2_ratio(acf) > 1
    w = np.linspace(0, np.pi, 1001)
    assert np.all(1 + 0.2 * np.cos(w) - 0.8 * np.cos(2 * w) >= -1e-12)   # 谱密度非负：合法的平稳过程


def test_reverse_regression_identities():
    x, y = R.make_exact(200, 2.0, 4.0, 1.0, 1.2, 0.6, np.random.default_rng(0))
    wrong, right = R.ols(x, y), R.ols(y, x)
    assert np.isclose(wrong["b"], 0.5) and np.isclose(wrong["r2"], 0.36)
    assert np.isclose(right["b"] * wrong["b"], 0.36) and np.isclose(right["r2"], wrong["r2"])
    b, a = R.recover_from_reverse(0.5, 0.36, 2.0, 4.0)
    assert np.isclose(b, right["b"]) and np.isclose(a, right["a"]) and np.isclose(a, 2.56)
    assert np.isclose(wrong["t"], right["t"])                          # 常规 t 两个方向相同
    assert np.isclose(R.r2_from_t(wrong["t"], 200), 0.36)


def test_hand_ols_matches_statsmodels():
    rng = np.random.default_rng(3)
    x, y = R.make_data(300, 0.4, rng, hetero=1.5)
    mine = R.ols(y, x)
    sm_fit = sm.OLS(y, sm.add_constant(x)).fit()
    assert np.isclose(mine["b"], sm_fit.params[1]) and np.isclose(mine["t"], sm_fit.tvalues[1])
    assert np.isclose(mine["t_hc0"], sm.OLS(y, sm.add_constant(x)).fit(cov_type="HC0").tvalues[1])
