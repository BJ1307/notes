import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import lemons as L  # noqa: E402
import cpprun  # noqa: E402


def test_prices():
    assert L.buyer_value(40) == 30 and not L.trades(40)
    assert L.trade_prices(0, 100) == []
    assert L.trade_prices(10, 100) == list(range(11, 31))
    assert max(range(11, 31), key=lambda P: L.surplus(P)) == 30


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "lemons.cpp"))
    out = subprocess.run([str(exe), "0", "100", "200000"], capture_output=True, text=True, check=True).stdout.split("\n")
    p40 = [l for l in out if l.startswith("40 ")][0].split()
    assert abs(float(p40[2]) - 30) < 0.3
