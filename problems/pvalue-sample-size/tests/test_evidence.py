"""第 26 题：公式自洽；贝叶斯后验和"模拟世界"里按 p 值分组的真实比例一致；Lindley 悖论；C++ 与 Python 一致。"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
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


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "evidence.cpp")
    cases = [(0.03, 20, 0.2, 0.3, 0.5), (0.03, 20000, 0.2, 0.3, 0.5), (0.001, 500, 0.1, 0.2, 0.8)]
    out = cpprun.run(exe, "".join(" ".join(map(str, c)) + "\n" for c in cases) + "sim 20 400000 0.3 7\n").strip().splitlines()
    for line, (p, n, d, tau, pn) in zip(out, cases):
        z = E.z_from_p(p); est, lo, hi = E.effect_and_ci(z, n); bf = E.bayes_factor_10(z, n, tau)
        want = [z, est, lo, hi, E.max_likelihood_ratio(z), E.likelihood_ratio(z, n, d), bf, E.posterior_null(bf, pn), E.sellke_bound(p), E.power(d, n)]
        assert np.allclose(list(map(float, line.split())), want, rtol=1e-9, atol=1e-300)
    sim_bin, sim_sig = map(float, out[-1].split())
    assert abs(sim_bin - E.posterior_null(E.bayes_factor_10(E.z_from_p(0.03), 20, 0.3))) < 0.04 and 0.1 < sim_sig < 0.25
