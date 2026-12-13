import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import rounds as R  # noqa: E402

O = (1, 1, 1, 6, 6, 6)


def test_basic_and_111666():
    assert R.round_probs(R.STD, R.STD) == (F(5, 12), F(1, 6), F(5, 12))
    assert R.game_win(R.STD, R.STD) == F(5, 16)
    assert R.round_probs(R.STD, O) == (F(5, 12), F(1, 6), F(5, 12))
    assert len(R.all_dice()) == 32
    assert all(R.game_win(d, R.STD) == F(5, 16) for d in R.all_dice())
    assert R.best_against(O) == (F(5, 12), [(2, 2, 2, 3, 6, 6)])


def test_same_die_and_pair():
    assert max(R.same_die_win(d) for d in R.all_dice()) == F(1, 3)
    assert R.same_die_win((1, 3, 3, 3, 5, 6)) == F(1, 3) and R.tie_prob((1, 3, 3, 3, 5, 6)) == F(1, 3)
    assert min(R.same_die_win(d) for d in R.all_dice()) == F(95, 432)
    best, pairs = R.best_pair()
    assert best == F(25, 48) and ((1, 4, 4, 4, 4, 4), (3, 3, 3, 4, 4, 4)) in pairs


def test_cards():
    assert R.cards_vs_die() == F(8, 27)
