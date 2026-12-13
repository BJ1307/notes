import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import usum as U  # noqa: E402


def test_exact_small():
    assert [U.prob_quarter(n) for n in range(1, 6)] == [F(1, 4), F(1, 8), F(9, 128), F(1, 24), F(13, 512)]
    assert U.prob_quarter(8) == F(31, 5040)


def test_rates():
    th, r = U.chernoff_rate()
    assert abs(th - 3.5935) < 1e-3 and abs(r - 0.66455) < 1e-4
    assert abs(U.chernoff_bound(1) - 0.6671) < 1e-3
    for n in (10, 20, 40):
        assert float(U.prob_quarter(n)) < U.chernoff_bound(n)
    assert abs(U.clt(12) - 0.00135) < 1e-4


def test_simulation():
    assert abs(U.simulate(5, 100000, 1) - 13 / 512) < 0.002
