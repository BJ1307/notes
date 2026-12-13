import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import runs as R  # noqa: E402


def test_no_reshuffle():
    assert R.stats() == (35, F(4, 7), F(8, 5), F(31, 7))


def test_reshuffle_half():
    for r in range(1, 5):
        for b in range(1, 6):
            assert R.reshuffle_last_black(r, b) == F(1, 2)
    assert abs(R.simulate_reshuffle(3, 4, 40000, 1) - 0.5) < 0.01
