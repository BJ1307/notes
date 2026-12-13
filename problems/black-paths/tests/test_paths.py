import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import paths as PA  # noqa: E402


def test_count():
    total, table = PA.count_lines()
    assert total == 39371 and table[1] == [2, 3, 3, 3, 2] and table[-1] == [5275, 9136, 10549, 9136, 5275]
    assert PA.expected_lines() == F(39371, 10 ** 10)
    assert PA.simulate(1.0, 5, 10, 5, 0) == 39371
