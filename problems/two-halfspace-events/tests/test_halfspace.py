import sys
from fractions import Fraction as F
from math import atan, pi, sqrt
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import halfspace as H  # noqa: E402


def test_independent_gaussian():
    assert abs(H.eff_corr(0) - 3 / sqrt(10)) < 1e-12
    p = H.gaussian_prob(0)
    assert abs(p - H.EXACT0) < 1e-12 and abs(p - H.wedge_angle() / (2 * pi)) < 1e-12
    assert abs(p - (0.25 + atan(3) / (2 * pi))) < 1e-12
    assert abs(H.mc(H.gauss_sampler(0), 400_000, np.random.default_rng(0)) - p) < 0.004


def test_non_gaussian_counterexamples():
    assert H.rademacher_prob() == F(1, 4)
    num, den = H.uniform_prob()
    assert num / den == F(7, 16)
    assert abs(H.mc(H.uniform_sampler, 400_000, np.random.default_rng(1)) - 7 / 16) < 0.004
    for q in np.linspace(0.01, 0.99, 99):
        if abs(q - 1 / 3) > 1e-9 and abs(q - 0.5) > 1e-9:
            assert abs(H.two_point_prob(q) - H.two_point_formula(q)) < 1e-12


def test_correlated_and_singular():
    for rho in np.linspace(-0.99, 0.99, 41):
        assert abs(H.eff_corr(rho) - H.eff_corr_closed(rho)) < 1e-12
        p = H.gaussian_prob(rho)
        assert abs(H.mc(H.gauss_sampler(rho), 200_000, np.random.default_rng(int(100 * (rho + 1)))) - p) < 0.006
    assert H.gaussian_prob(-1.0) == 0.0
    assert abs(H.gaussian_prob(1.0) - 0.5) < 1e-12
    assert abs(H.gaussian_prob(-1 + 1e-12) - 0.25) < 1e-5
