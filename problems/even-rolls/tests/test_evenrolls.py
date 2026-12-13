import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import evenrolls as EV  # noqa: E402


def test_distribution():
    dist, ps = EV.length_dist(40)
    assert ps == F(1, 3) and dist[:3] == [F(1, 2), F(1, 4), F(1, 8)]
    assert abs(float(sum(k * p for k, p in enumerate(dist))) - 1) < 1e-9
    L, rolls = EV.simulate(40000, 2)
    assert abs(L - 2) < 0.03 and abs(rolls - 6) < 0.15
