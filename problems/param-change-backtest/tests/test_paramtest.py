import sys
from math import comb
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import paramtest as P  # noqa: E402


def test_sign_test_matches_scipy():
    assert abs(P.sign_test_p(6, 8) - 37 / 256) < 1e-15
    assert abs(P.sign_test_p(6, 8) - stats.binomtest(6, 8, 0.5, alternative="greater").pvalue) < 1e-12
    assert abs(P.sign_test_p(6, 8, two_sided=True) - stats.binomtest(6, 8, 0.5).pvalue) < 1e-12


def test_t_formula_against_simulation():
    better, imp = P.simulate_null(20000, rho=0.99)
    # 零假设下"总提高比例"的标准差，换算成 t=1 对应的提高比例，应该和公式一致
    frac_at_t1 = 1 / P.t_of_improvement(1.0, 2.0, 168, 0.99)
    assert abs(imp.std() / frac_at_t1 - 1) < 0.1


def test_null_month_counts_are_binomial():
    better, _ = P.simulate_null(20000, rho=0.99)
    freq = np.bincount(better, minlength=9) / len(better)
    exact = np.array([comb(8, k) for k in range(9)]) / 256
    assert np.abs(freq - exact).max() < 0.01


def test_time_beats_universe_formula():
    for sc, si in [(1.0, 3.0), (0.3, 3.0), (0.0, 3.0)]:
        base = P.var_of_mean(40, 20, sc, si)
        more_t, more_n = P.var_of_mean(80, 20, sc, si), P.var_of_mean(40, 40, sc, si)
        assert more_t <= more_n + 1e-15 and more_t <= base
        assert abs(P.simulate_time_vs_universe(40, 20, sc, si) / base - 1) < 0.08


def test_days_needed_and_absolute_reading():
    T = P.days_needed(0.04, 2.0, 0.999)
    assert abs(P.t_of_improvement(0.04, 2.0, T, 0.999) - 2.0) < 1e-9
    assert 300 < T < 330
    assert 3000 < P.days_needed(0.04, 2.0, 0.99) < 3300
    assert abs(P.t_absolute(0.04, 0.0005, 168) - 6.17) < 0.01 and abs(P.t_absolute(0.04, 0.003, 168) - 1.03) < 0.01
