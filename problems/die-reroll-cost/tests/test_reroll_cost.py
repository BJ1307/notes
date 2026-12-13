import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import reroll_cost as RR  # noqa: E402


def test_examples():
    assert RR.best(6, 1) == ([3, 4], 4)
    assert RR.best(6, F(1, 2)) == ([4, 5], F(9, 2))
    assert RR.best(100, 1) == ([87], F(1223, 14))
    assert abs(RR.value_iteration(100, 1) - 1223 / 14) < 1e-8
    assert RR.best(6, 100) == ([1], F(7, 2))
