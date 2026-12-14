import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import slots as S  # noqa: E402


def test_values():
    assert S.single_play_value(4) == 0 and S.single_play_value(20) == 4
    assert S.posterior_good(3) == F(1, 9)
    assert abs(float(S.expected_max_good_iid()) - 19) < 1e-5 and S.expected_max_good_fixed() == F(210, 11)
    assert S.expected_max_good_fixed_brute() == F(210, 11)
    assert S.best_k(10**3) == 6 and S.best_k(10**4) == 10 and S.best_k(10**6) == 16
    for T in (10**3, 10**4, 10**6):
        assert abs(S.best_k(T) - S.rule_of_thumb(T)) < 1.5
    assert S.next_good_fixed(0) == F(1, 2) and S.next_good_fixed(1) == F(29, 57)


def test_extensions():
    for q in (0.5, 0.25, 0.1):
        for T in (10**3, 10**4):
            assert abs(S.best_k_q(T, q, 80) - S.rule_q(T, q)) < 4
    assert abs(S.expected_profit_q(10**4, 10, 0.5) - S.expected_profit(10**4, 10)) < 1e-6
    v, path = S.optimal_variable_k(1000)
    kb = S.best_k(1000)
    assert v >= S.expected_profit(1000, kb) - 1e-6 and v - S.expected_profit(1000, kb) < 1
    assert path[-2:] == [0, 0] and path[0] == 6
