import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import rwstop as W  # noqa: E402


def test_expected_steps_and_price():
    for N in (2, 5, 9):
        m = W.expected_steps_linear(N)
        assert np.allclose(m, [N * N - i * i for i in range(-N, N + 1)])
    s, p = W.simulate_steps(6, 2, trials=40_000, seed=3)
    assert abs(s.mean() - 32) < 4 * s.std() / np.sqrt(len(s))
    assert abs((p == 6).mean() - 8 / 12) < 0.01


def test_value_function_is_concave_majorant():
    i, f = W.example_f()
    V, _ = W.value_iteration(f)
    H, _ = W.concave_majorant(i.astype(float), f)
    assert np.allclose(V, H, atol=1e-10)
    stop = np.isclose(V, f)
    k = list(i).index(0)
    mean, _, se = W.simulate_policy(f, k, stop, trials=60_000, seed=5)
    assert abs(mean - V[k]) < 4 * se
