import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import poker as K  # noqa: E402


def test_values():
    assert abs(K.a_ev(lambda x: x > 0.5, 1.0) - 125) < 1e-6
    assert abs(K.a_ev(lambda x: x > 0.5, 0.625) - 96.875) < 1e-6
    assert K.solve_equilibrium() == (F(1, 10), F(7, 10), F(2, 5))
    assert K.a_ev_exact_equilibrium() == 110
    assert abs(K.a_ev(lambda x: x < 0.1 or x > 0.7, 0.4) - 110) < 1e-6
    assert abs(K.b_call_ev(0.5, 0.1, 0.7)) < 1e-9 and K.b_call_ev(0.05, 0.1, 0.7) < 0 < K.b_call_ev(0.8, 0.1, 0.7)
