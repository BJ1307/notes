import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import r2eval as E  # noqa: E402


def test_hand_example():
    b, r2 = E.ols_fit(np.array([1, 2, 3, 4, 5.0])[:, None], np.array([2, 1, 4, 3, 5.0]))
    assert np.allclose(b, [0.6, 0.8]) and abs(r2 - 0.64) < 1e-12


def test_noise_regressors_and_null_r2():
    r2, adj, oos = E.noise_regressors(100, 50, 100, 1)
    assert r2 > 0.5 and abs(adj) < 0.1 and oos < 0
    for k in (5, 50):
        assert abs(E.null_r2(100, k, 200, 7) - k / 99) < 0.02


def test_spurious_and_best_of_noise():
    lr, lt, dr, dt = E.spurious(500, 100, 3)
    assert lt > 0.6 and dt < 0.15
    assert E.spurious_share(50, 200, 3) < E.spurious_share(1000, 200, 3)
    t_in, t_out = E.best_of_noise(100, 1000, 100, 11)
    assert t_in > 2.4 and abs(t_out) < 0.4


def test_timing_sharpe_matches_formula():
    sim, th = E.timing_sharpe(0.1, 252 * 40, 4)
    assert abs(sim - th) < 0.4
