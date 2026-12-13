import sys
from fractions import Fraction as F
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import paintopt as P


def test_contract_and_blind():
    assert P.contract_value() == 23
    assert P.blind_value() == F(19, 2)
    assert P.contract_value() - P.blind_value() == F(27, 2)


def test_resale():
    val, b = P.resale_naive()
    assert val == F(593, 20) and b == F(19, 2)
    assert P.conditional_mean({50, 5}) == F(215, 7)
    assert not any(row[3] for row in P.rational_market())   # 任何正价格都不成交
