import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import lemons as L  # noqa: E402


def test_main():
    assert L.buyer_value(40) == 30 and not L.trades(40)
    assert L.trade_prices(0, 100) == []
    ok = L.trade_prices(10, 100)
    assert ok[0] == 11 and ok[-1] == 30
    assert L.surplus(30) == F(20, 9)


def test_extensions():
    assert L.max_price_k(10, F(3, 2)) == 30 and L.max_price_k(10, F(5, 4)) == F(50, 3)
    assert L.trade_prices(10, 100, F(5, 4))[-1] == 16 and L.trade_prices(10, 100, F(9, 5))[-1] == 90
    assert L.trade_prices(0, 100, F(2))[-1] == 100
    assert L.cond_mean_power(40, 0) == 20 and L.cond_mean_power(40, 1) == F(80, 3)
    assert abs(L.simulate_power(40, 1.0) - 40) < 0.3 and abs(L.simulate_power(40, 0.0) - 30) < 0.3
