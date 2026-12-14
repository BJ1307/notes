import random
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import tablelegs as L  # noqa: E402


def test_quarter():
    assert L.wendel(3) == F(1, 4) and L.wendel(4) == F(1, 2) and L.wendel(5) == F(11, 16)
    assert abs(L.simulate(3, "circle", 100000) - 0.25) < 0.01
    assert abs(L.simulate(3, "disk", 100000) - 0.25) < 0.01


def test_extensions():
    rng = random.Random(7)
    for _ in range(300):
        pts = [(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(3)]
        assert L.sign_patterns(pts) == 2
    assert abs(L.stand_prob_shape("square", 1_000_000) - 0.25) < 0.002
    assert L.stand_prob_shape("triangle", 1_000_000) < 0.248
    assert L.stand_prob_shape("semidisk", 1_000_000) < 0.2495
