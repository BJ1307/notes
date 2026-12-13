import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import eqcorr as Q  # noqa: E402


def test_bounds():
    for n in range(2, 12):
        lo = float(Q.min_rho(n))
        assert Q.is_valid(n, lo) and not Q.is_valid(n, lo - 1e-3)
        assert Q.is_valid(n, 1.0) and not Q.is_valid(n, 1.001)
        assert abs(Q.var_sum(n, lo)) < 1e-12


def test_eigenvalues():
    ev = Q.eigenvalues(5, 0.3)
    assert np.allclose(ev, sorted([1 + 4 * 0.3] + [0.7] * 4))


def test_constructions():
    S = Q.sample_three_cyclic(50000)
    assert np.allclose(np.corrcoef(S)[np.triu_indices(3, 1)], -0.5, atol=0.02)
    assert abs(S.sum(0)).max() < 1e-12
    S4 = Q.sample_min(4, 50000)
    assert np.allclose(np.corrcoef(S4)[np.triu_indices(4, 1)], -1 / 3, atol=0.02)
    lo, hi = Q.third_corr_range(0.9, 0.9)
    assert abs(lo - 0.62) < 1e-12 and abs(hi - 1) < 1e-12
    assert not Q.is_valid(3, -0.6)
