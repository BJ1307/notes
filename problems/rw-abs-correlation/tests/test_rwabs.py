import sys
from math import pi, sqrt
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import rw_sim  # noqa: E402
import rwabs as W  # noqa: E402


def test_mean_distance():
    assert abs(W.mean_distance(2) - 4 / pi) < 1e-12
    assert abs(W.mean_distance(3) - 1.5745972375518937) < 1e-8
    assert abs(W.mean_distance(4) - 1.7990924798428510) < 1e-8


def test_exact_values():
    assert abs(W.corr_abs_exact(1) - (pi - 4) / (pi ** 2 / 2 - 4)) < 1e-12
    assert abs(W.corr_sq_exact(1) + 1) < 1e-12
    assert all(W.corr_abs_exact(n) < 0 for n in range(1, 30))
    assert abs(50 * W.corr_abs_exact(50) - 50 * W.corr_abs_asymptotic(50)) < 0.01


def test_simulation_matches():
    sim = rw_sim.corr_abs(4, 400000, seed=2)
    exact = [W.corr_abs_exact(n) for n in range(1, 5)]
    assert np.all(np.abs(sim - exact) < 0.006)
    naive, rot = W.simulate_all(4, 400000, seed=3)
    assert np.all(np.abs(rot - exact) < 0.004)
    rng = np.random.default_rng(0)
    th = rng.uniform(0, 2 * np.pi, (400000, 3))
    x, y = np.cos(th).sum(1), np.sin(th).sum(1)
    assert abs(np.corrcoef(x, y)[0, 1]) < 0.006
    assert abs(np.corrcoef(x * x, y * y)[0, 1] - W.corr_sq_exact(3)) < 0.006
