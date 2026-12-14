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


def test_three_dims_and_box_muller():
    assert abs(D.exact3(1) - 0.19875) < 1e-4
    assert abs(D.simulate3(1, 60000, 2) - D.exact3(1)) < 0.01
    m, v, p = D.box_muller(60000, 3)
    assert abs(m) < 0.02 and abs(v - 1) < 0.03 and abs(p - D.exact(1)) < 0.01
