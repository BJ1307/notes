import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import kids as K  # noqa: E402


def test_kids():
    t = K.table()
    assert t["BB"] == F(47, 200) and t["BG"] == F(53, 200)
    p = K.p_second_boy_given_first_boy()
    assert p == F(47, 100)
    assert K.fair_odds(p) == (F(53, 47), F(100, 47))
    assert K.correlation() == F(-3, 50)


def test_range():
    lo, hi = K.range_without_order_assumption()
    assert lo == F(47, 153) and hi == 1
