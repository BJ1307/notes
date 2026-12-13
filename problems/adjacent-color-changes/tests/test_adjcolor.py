import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import adjcolor as A  # noqa: E402
import adjcolor_sim as S  # noqa: E402


def test_mean_var_match_brute_force():
    for n1 in range(1, 7):
        for n2 in range(1, 7):
            d = A.brute(n1, n2)
            mean = sum(c * p for c, p in d.items())
            var = sum(c * c * p for c, p in d.items()) - mean * mean
            assert mean == A.exact_mean(n1, n2)
            assert var == A.exact_var(n1, n2) == A.var_formula(n1, n2)
            assert d == A.exact_pmf(n1, n2)


def test_equal_counts_closed_forms():
    for n in range(1, 30):
        assert A.exact_mean(n, n) == n
        assert A.exact_var(n, n) == F(n * (n - 1), 2 * n - 1)
    assert A.exact_var(10, 10) == F(90, 19)


def test_simulation_and_runs_needed():
    mean, se, (lo, hi), z = S.simulate(M=200_000, seed=1)
    assert abs(z) < 4 and lo < 10 < hi + 4 * se
    sigma = float(A.exact_var(10, 10)) ** 0.5
    assert A.runs_needed(sigma, 0.01) == 181964
    zs = A.repeated_z(10, 10, 2000, 200, seed=2)
    assert abs(zs.mean()) < 0.3 and 0.8 < zs.std() < 1.2
