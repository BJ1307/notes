import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import dice3 as D  # noqa: E402


def test_one_die():
    assert D.one_die() == (F(7, 2), F(35, 12))


def test_sum_counts():
    c = D.sum_dist(3)
    assert sum(c.values()) == 216
    assert [c[s] for s in (15, 16, 17, 18)] == [10, 6, 3, 1]
    assert all(c[s] == c[21 - s] for s in range(3, 19))
    assert c[10] == c[11] == 27


def test_tail_and_combos():
    assert D.tail(15) == F(5, 54)
    assert D.combos(15) == {(6, 6, 3): 3, (6, 5, 4): 6, (5, 5, 5): 1}
    p, z = D.normal_tail(15)
    assert abs(z - 4 / (35 / 4) ** 0.5) < 1e-12 and 0.087 < p < 0.089


def test_four_dice():
    assert D.tail(20, 4) == F(70, 1296)
