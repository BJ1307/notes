import math
import sys
from pathlib import Path

import numpy as np
from scipy import integrate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import mixcoin as M  # noqa: E402


def test_pdf_cdf_consistent():
    assert abs(integrate.quad(M.pdf, -60, 60)[0] - 1) < 1e-10
    for z in (-3.0, -0.5, 0.0, 1.0, 2.5):
        assert abs(integrate.quad(M.pdf, -60, z)[0] - M.cdf(z)) < 1e-9
    assert M.cdf(0) == 0.5


def test_simulation_matches():
    z = M.simulate(400_000, seed=3)
    assert abs(z.var() - 2.5) < 0.03 and abs(np.mean(z <= 1) - M.cdf(1)) < 0.003
    assert abs(np.mean(np.abs(z) > 3) - M.tail_prob(3)) < 0.002
    assert M.moments()[3] == 4.08


def test_posterior():
    assert abs(M.posterior_heads(0) - 2 / 3) < 1e-12
    assert M.posterior_heads(3) < 0.1
