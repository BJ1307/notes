import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import dicemarket as DM  # noqa: E402


def test_probabilities():
    assert DM.p_below() == F(181, 216)
    assert [DM.p_below(14, (d,)) for d in range(1, 7)] == [F(k, 36) for k in (36, 35, 33, 30, 26, 21)]
    assert sum(DM.p_below(14, (d,)) for d in range(1, 7)) / 6 == F(181, 216)


def test_fair_and_sd():
    assert DM.fair() == F(21, 2) and DM.fair((4,)) == 11
    assert abs(DM.sd_remaining() ** 2 - 35 / 4) < 1e-12 and abs(DM.sd_remaining((4,)) ** 2 - 35 / 6) < 1e-12


def test_kelly():
    p = F(181, 216)
    assert DM.kelly_from_price(p, F(1, 2)) == DM.kelly_binary(p, 1) == 2 * p - 1
    assert DM.kelly_from_price(p, p) == 0
    assert abs(DM.kelly_contracts(100, 10.5, (4,)) - 8.44) < 0.01
    assert DM.kelly_contracts(100, 11, (4,)) == 0.0
    assert abs(DM.kelly_contracts(100, 10, ()) - 5.62) < 0.01
