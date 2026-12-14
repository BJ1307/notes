import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import highestpay as H  # noqa: E402


def test_single_and_equilibrium():
    assert abs(H.single(100 / 3) - 50 / 3) < 1e-12
    assert abs(H.A - 11.938207) < 1e-5 and abs(H.B - 28.211354) < 1e-5
    assert abs(H.G(H.B) - 1) < 1e-12
    inside = [H.payoff_vs_equilibrium(x, 20001) for x in np.linspace(H.A + 0.01, H.B - 0.01, 9)]
    assert max(inside) - min(inside) < 5e-4 and abs(inside[0] - H.A) < 1e-3
    assert all(H.payoff_vs_equilibrium(x, 20001) < H.A - 1e-3 for x in (5, 10, 32, 45, 70))
    assert abs(H.simulate(20, 200000) - H.A) < 0.2


def test_extensions():
    assert abs(400 - np.sqrt(150000) - 12.7017) < 1e-3
    assert H.pure_best_response(10)[0] == 30 and H.pure_best_response(15) == (15, 15)
    x, v = H.k_random(2)
    assert abs(x - 100 / np.sqrt(6)) < 1e-9 and abs(v - x * 2 / 3) < 1e-9
    for k in (1, 2, 3):
        x, v = H.k_random(k)
        assert abs(H.k_random_sim(k, x) - v) < 0.2
        assert H.k_random_sim(k, 0.85 * x) < v and H.k_random_sim(k, 1.15 * x) < v
