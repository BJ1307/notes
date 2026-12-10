"""第 55 题：各检验和 scipy 一致；z² = 卡方；模拟的误报率、检验力合理；C++ 和 Python 一致。"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import abtest as A  # noqa: E402


def test_against_scipy():
    from scipy.stats import chi2_contingency, fisher_exact
    t = [[A.K_A, A.N_A - A.K_A], [A.K_B, A.N_B - A.K_B]]
    r = A.two_prop_z()
    c = A.chi_square()
    assert abs(r["z"] ** 2 - c["chi2"]) < 1e-9
    assert abs(c["chi2"] - chi2_contingency(t, correction=False)[0]) < 1e-9
    assert abs(A.chi_square(yates=True)["chi2"] - chi2_contingency(t)[0]) < 1e-9
    f = A.fisher_exact()
    assert abs(f["p_two"] - fisher_exact(t).pvalue) < 1e-9
    assert abs(f["p_one"] - fisher_exact(t, alternative="less").pvalue) < 1e-9
    assert 0.02 < r["p"] < 0.025 and 0.005 < A.wald_ci()["lo"] < 0.006


def test_bayes_and_power():
    from scipy.stats import beta
    import numpy as np
    rng = np.random.default_rng(0)
    a = beta(1 + A.K_A, 1 + A.N_A - A.K_A).rvs(400_000, random_state=rng)
    b = beta(1 + A.K_B, 1 + A.N_B - A.K_B).rvs(400_000, random_state=rng)
    assert abs(A.bayes_prob() - (b > a).mean()) < 0.002
    assert 0.6 < A.power(0.10, 0.125, A.N_A, A.N_B) < 0.7
    n = A.n_equal(0.10, 0.125)
    assert abs(A.power(0.10, 0.125, int(n) + 1, int(n) + 1) - 0.8) < 0.01


def test_simulation_and_cpp():
    p0 = (A.K_A + A.K_B) / (A.N_A + A.N_B)
    reps = 4000
    h0, h1 = A.simulate(p0, p0, reps, 7), A.simulate(0.10, 0.125, reps, 8)
    any_, last, _ = A.peeking(p0, reps, 9)
    assert 0.04 < h0 < 0.06 and 0.6 < h1 < 0.7 and any_ > 0.15 and 0.04 < last < 0.06
    exe = cpprun.compile_cpp(HERE.parent / "code" / "abtest.cpp")
    v = cpprun.run(exe, f"sim {reps}\n").split()
    assert float(v[1]) == h0 and float(v[3]) == h1 and float(v[5]) == any_ and float(v[7]) == last
    out = {ln.split()[0]: ln.split() for ln in cpprun.run(exe, "tests\n").splitlines()}
    assert abs(float(out["z"][1]) - A.two_prop_z()["z"]) < 1e-10
    assert abs(float(out["fisher"][1]) - A.fisher_exact()["p_two"]) < 1e-10
    assert abs(float(out["bayes"][1]) - A.bayes_prob()) < 1e-9
