import sys
from fractions import Fraction as Fr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import parimutuel as P  # noqa: E402

H = Fr(1, 2)


def test_pool_example_and_implied():
    assert P.back_per_dollar(100, 300) == 4 and P.back_per_dollar(300, 100) == Fr(4, 3)
    assert P.implied(3, 7) == Fr(3, 10) and P.implied(3, 7) + P.implied(7, 3) == 1


def test_first_two_questions():
    assert P.side_to_bet(5, 5, Fr(2, 5)) == "B" and P.side_to_bet(3, 7, H) == "A"
    assert P.bet_outcomes(Fr(1), 5, 5, Fr(3, 5))[3] == Fr(1, 10)        # 1 美元押 B（B 的胜率 0.6）
    assert P.bet_outcomes(Fr(1), 3, 7, H) == (Fr(11, 4), Fr(7, 4), -1, Fr(3, 8))


def test_add_to_reach_equals_zero_ev_bet():
    assert P.add_to_reach(3, 7, H) == 4 and P.implied(7, 7) == H
    assert P.bet_outcomes(Fr(4), 3, 7, H)[3] == 0
    for a, b, p in [(3, 7, H), (2, 9, Fr(1, 3)), (5, 5, Fr(7, 10)), (30, 70, Fr(2, 5))]:
        assert P.add_to_reach(a, b, p) == P.zero_ev_bet(a, b, p)


def test_rule_matches_brute_force():
    import itertools
    for a, b in itertools.product(range(1, 8), repeat=2):
        for k in range(1, 10):
            p = Fr(k, 10)
            best = max((P.bet_outcomes(Fr(x, 50), a, b, p)[3], "A") for x in range(1, 60))
            bestB = max((P.bet_outcomes(Fr(x, 50), b, a, 1 - p)[3], "B") for x in range(1, 60))
            brute = "A" if best[0] > 0 else ("B" if bestB[0] > 0 else "不押")
            assert brute == P.side_to_bet(a, b, p)


def test_take_creates_no_bet_zone():
    assert P.side_to_bet(5, 5, H, Q=Fr(17, 20)) == "不押"
    assert P.side_to_bet(3, 7, H, Q=Fr(17, 20)) == "A"


def test_simulation_and_brute():
    m, se = P.simulate_bet(1, 5, 5, Fr(3, 5), n=200_000)
    assert abs(m - 0.1) < 4 * se
    assert P.brute_rule_agreement(amax=4) == (144, 144)
