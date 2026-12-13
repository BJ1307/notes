import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import baccarat as B  # noqa: E402


def test_two_card_totals():
    c = B.two_card_counts()
    assert c == [25] + [16] * 9 and sum(c) == 169
    assert B.natural() == F(32, 169)
    nn = 1 - B.natural()
    assert 1 - nn ** 2 == F(9792, 28561)
    assert (B.dist()[6] + B.dist()[7]) / nn == F(32, 137) and B.dist()[0] / nn == F(25, 137)


def test_tie():
    assert B.tie_two_card() == F(2929, 28561) and B.tie_two_card(True) == F(2417, 18769)
    assert B.tie_ev(F(1, 9)) == 0 and B.tie_ev(0.0952) < 0 < B.tie_ev(B.tie_two_card(True))


def test_finite_decks():
    assert B.deck_natural(1) == F(42, 221)
    assert abs(float(B.deck_natural(8)) - 32 / 169) < 0.001


def test_third_card_variant():
    _, P = B.final_distribution()
    assert [x * 2197 for x in P] == [180] + [153] * 5 + [313] * 4
    assert B.tie_final() == F(541321, 4826809) and B.tie_final() > F(1, 9)
    q = [x / sum(B.MIN_TIE_Q) for x in B.MIN_TIE_Q]
    assert 0.1 <= float(B.tie_final(q)) < 0.1000005
