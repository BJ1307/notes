import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import waitstates as WS  # noqa: E402


def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def test_expectations():
    assert WS.expected_wait("HT")[0] == 4 and WS.expected_wait("HH")[0] == 6
    exp = {"HHH": 14, "HHT": 8, "HTH": 10, "HTT": 8, "THH": 8, "THT": 10, "TTH": 8, "TTT": 14}
    assert {w: WS.expected_wait(w)[0] for w in WS.all_patterns(3)} == exp
    assert WS.expected_wait("HTH") == [10, 8, 6] and WS.expected_wait("HHH") == [14, 12, 8]


def test_distributions():
    dht, dhh = WS.wait_dist("HT", 30), WS.wait_dist("HH", 30)
    assert all(dht[k - 1] == F(k - 1, 2 ** k) for k in range(1, 31))
    assert all(dhh[k - 1] == F(fib(k - 1), 2 ** k) for k in range(2, 31))
    assert abs(sum(k * p for k, p in enumerate(WS.wait_dist("HHT", 200), 1)) - 8) < 1e-9


def test_occurrences():
    assert WS.occurrences("HTHTH", "HTH") == [3, 5]
    assert abs(WS.simulate("HTH", 40000, seed=1) - 10) < 0.3
