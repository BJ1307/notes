import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import stairs as ST  # noqa: E402


def test_counts():
    for n in range(1, 16):
        assert ST.any_steps(n) == ST.count(n, range(1, n + 1))
        assert ST.even_steps(n) == ST.count(n, range(2, n + 1, 2))
        assert ST.one_two(n) == ST.count(n, [1, 2])
    assert (ST.any_steps(10), ST.even_steps(10), ST.one_two(10)) == (512, 16, 89)
