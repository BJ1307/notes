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


def test_extensions():
    assert P.contract_value(price=30) == 37 and P.info_value(30) == F(15, 2)
    assert P.info_value(F(119, 2)) == F(403, 20)
    for K in (0, 5, 30, 50, F(119, 2)):
        assert P.info_value(K) == P.put_value(K)
    best = max((P.info_value(F(k, 2)), F(k, 2)) for k in range(0, 401))
    assert best[1] == F(119, 2)
    assert P.partition_value([{200, 90}, {50, 5}]) == 23
    assert P.partition_value([{200}, {90, 50, 5}]) == 15
    assert P.partition_value([{200, 5}, {90, 50}]) == F(19, 2)
