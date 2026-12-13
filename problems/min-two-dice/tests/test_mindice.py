import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import mindice as M  # noqa: E402


def test_expected_min():
    assert M.expected_min() == F(299, 25) == M.brute()
    assert M.shortfall() == F(26, 25)


def test_variants():
    assert M.expected_min(100, 100) == F(338350, 10000)
    assert M.expected_min(6, 6) == F(91, 36)
    assert F(101, 2) + 13 - M.expected_min() == F(5154, 100)


def test_general_formula():
    for a in range(1, 40):
        for b in range(1, a + 1):
            assert M.expected_min(a, b) == F(b + 1, 2) - F((b - 1) * (b + 1), 6 * a)
