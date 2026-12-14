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


def test_general_bet_size():
    assert K.general_equilibrium(F(1, 2)) == (F(1, 10), F(7, 10), F(2, 5))
    assert K.general_equilibrium(1) == (F(1, 9), F(7, 9), F(5, 9))
    assert K.general_a_ev(F(1, 2), 200) == 110
    for r in (F(1, 4), F(1, 2), 1, 2):
        b, a, c = K.general_equilibrium(r)
        assert b / (b + 1 - a) == F(r) / (1 + 2 * F(r))          # 诈唬占下注范围的比例 = s/(P + 2s)
        assert K.best_response_gaps(r) == (True, True)
    assert abs(K.a_ev(lambda x: True, 0.25) - 87.5) < 1e-6           # A 总下注，B 在 y > 1/4 跟注
