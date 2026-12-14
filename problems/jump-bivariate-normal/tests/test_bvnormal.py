import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import bvnormal as B  # noqa: E402


def test_closed_forms_and_general_formula():
    assert B.cond_given_x1(1) == (0.5, 0.75)
    m, v = B.cond_given_sum(1)
    assert abs(m - 0.5) < 1e-15 and abs(v - 0.25) < 1e-15
    assert np.allclose(B.schur(B.SIGMA, [0, 1], [1, 0], 1), (0.5, 0.75))
    assert np.allclose(B.schur(B.SIGMA, [0, 1], [1, 1], 1), (0.5, 0.25))


def test_symmetry_for_any_rho():
    for rho in (-0.9, 0.0, 0.3, 0.99):
        S = np.array([[1, rho], [rho, 1]])
        assert np.isclose(B.schur(S, [0, 1], [1, 1], 1)[0], 0.5)


def test_monte_carlo():
    o = B.mc_conditionals(n=1_000_000, h=0.02, seed=5)
    assert abs(o["m1"] - 0.5) < 4 * np.sqrt(0.75 / o["n1"])
    assert abs(o["m2"] - 0.5) < 4 * np.sqrt(0.25 / o["n2"])
    assert abs(o["v1"] - 0.75) < 0.05 and abs(o["v2"] - 0.25) < 0.03
