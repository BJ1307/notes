import sys
from math import log
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import nestunif as U  # noqa: E402


def test_simulation_and_integral_equation():
    for N in (2, 10, 100):
        T = U.simulate_T(N, trials=100_000, seed=3)
        assert abs(T.mean() - (1 + log(N))) < 4 * T.std() / np.sqrt(len(T))
        assert abs(U.integral_equation(N, h=1e-3) - (1 + log(N))) < 1e-4
    assert (U.simulate_T(0.5, trials=1000) == 1).all()


def test_poisson_shape():
    T = U.simulate_T(100, trials=200_000, seed=4)
    for j in range(8):
        assert abs((T - 1 == j).mean() - U.poisson_pmf(j, log(100))) < 0.005
