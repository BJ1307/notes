"""第 26 题：公式自洽；贝叶斯后验和"模拟世界"里按 p 值分组的真实比例一致；Lindley 悖论。"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import evidence as E  # noqa: E402


def test_z_p_roundtrip_and_effect():
    z = E.z_from_p(0.03)
    assert np.isclose(E.p_from_z(z), 0.03)
    d, lo, hi = E.effect_and_ci(z, 100)
    assert np.isclose(d, z / 10) and np.isclose(hi - lo, 2 * 1.959963984540054 / 10)


def test_bayes_factor_matches_numerical_integral():
    z, n, tau = 2.17, 50, 0.3
    dhat = z / np.sqrt(n)
    grid = np.linspace(-3, 3, 200001)
    like_h1 = np.trapezoid(norm.pdf(dhat, grid, 1 / np.sqrt(n)) * norm.pdf(grid, 0, tau), grid)
    like_h0 = norm.pdf(dhat, 0, 1 / np.sqrt(n))
    assert np.isclose(E.bayes_factor_10(z, n, tau), like_h1 / like_h0, rtol=1e-6)


def test_lindley_bf_decreases_with_n_at_fixed_p():
    z = E.z_from_p(0.03)
    bfs = [E.bayes_factor_10(z, n, 0.3) for n in [10, 100, 1000, 10000, 100000]]
    assert all(a > b for a, b in zip(bfs[1:], bfs[2:])) and bfs[-1] < 0.15 and bfs[1] > bfs[0]
    assert np.isclose(E.max_likelihood_ratio(z), np.exp(z * z / 2))


def test_posterior_matches_simulated_world():
    for n in [20, 2000]:
        null, delta, z, p = E.simulate_world(n, n_studies=600000, seed=1)
        b = (p > 0.025) & (p < 0.035)
        # 在这个窄的分组里，P(H0 | p) 应该接近用 p = 0.03 算的后验
        assert abs(null[b].mean() - E.posterior_null(E.bayes_factor_10(E.z_from_p(0.03), n, 0.3))) < 0.04


def test_significance_event_vs_exact_p():
    a = E.simulate_world(20, seed=2); b = E.simulate_world(20000, seed=2)
    assert a[0][a[3] < 0.05].mean() > b[0][b[3] < 0.05].mean()                       # "p < 0.05" 这件事：大样本更可靠
    pa = (a[3] > 0.02) & (a[3] < 0.04); pb = (b[3] > 0.02) & (b[3] < 0.04)
    assert a[0][pa].mean() < b[0][pb].mean()                                           # "p ≈ 0.03" 这个值：小样本证据更强


def test_exaggeration_small_sample():
    m, s = E.exaggeration(0.2, 20)
    assert m > 2 and E.exaggeration(0.2, 2000)[0] < 1.05
    assert np.isclose(E.power(0.2, 20), norm.sf(1.959963984540054 - 0.2 * np.sqrt(20)) + norm.cdf(-1.959963984540054 - 0.2 * np.sqrt(20)))


def test_equivalence_test():
    from scipy.stats import norm
    z = E.z_from_p(0.03); n = 20000
    d, se = z / np.sqrt(n), 1 / np.sqrt(n)
    assert abs((0.05 - d) / se - 4.90) < 0.01 and norm.sf((0.05 - d) / se) < 1e-6
