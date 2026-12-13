import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import disk as D  # noqa: E402


def test_formula():
    for c in (0.1, 1, 2, 5):
        assert abs(D.exact(c) - D.ring_sum(c, 4000)) < 1e-6
    assert abs(D.exact(1) - 0.39347) < 1e-5
    assert abs(D.simulate(1, 60000, 1) - D.exact(1)) < 0.01
