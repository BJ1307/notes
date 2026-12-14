import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import hermpoly as H  # noqa: E402


def test_identity_fails_and_root():
    assert np.allclose(H.matpoly(np.eye(3)), 3 * np.eye(3))
    l0 = H.real_root()
    assert abs(H.f(l0) - 1) < 1e-12 and 0.63 < l0 < 0.64
    real = [r for r in H.all_roots() if abs(r.imag) < 1e-9]
    assert len(real) == 1 and abs(real[0].real - l0) < 1e-9


def test_hermitian_solution_is_scalar():
    for seed in range(5):
        d, res = H.solve_hermitian_by_iteration(n=5, seed=seed)
        assert d < 1e-12 and res < 1e-12
    assert H.spectral_map_check() < 1e-9


def test_non_hermitian_solutions_exist():
    o = H.non_hermitian_examples()
    assert o["companion_residual"] < 1e-12 and not o["companion_is_symmetric"]
    assert o["diag_residual"] < 1e-12
    assert H.min_gap_between_roots() > 0.5
