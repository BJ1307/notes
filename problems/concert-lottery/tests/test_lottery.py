import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import lottery as L  # noqa: E402


def test_fan_and_scalper():
    assert L.fan_prob(1) == F(1, 4) and L.fan_prob(25) == F(13, 100)
    best, rs, _ = L.best_scalper()
    assert best == F(325, 2) and rs == [25, 26]
    assert L.scalper_profit(10) == F(205, 2)


def test_subscription():
    assert abs(float(L.sub_value_deterministic(33)) - 1.515) < 0.01
    assert abs(float(L.sub_value_deterministic(34)) + 2.94) < 0.01
    p = L.binomial_equilibrium()
    assert abs(p - 0.16575) < 0.002 and abs(199 * p - 33.0) < 0.5


def test_simulation_matches():
    assert abs(L.simulate_scalper(25, 40000, 1) - 162.5) < 3
