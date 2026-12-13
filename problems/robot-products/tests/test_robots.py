import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import robots as RB  # noqa: E402


def test_counts():
    R, P, hist = RB.run()
    assert (R, P) == (16489832613, 16489832513) and R - P == 100
    assert [h[0] for h in hist[:12]] == [1, 2, 3, 5, 7, 10, 13, 17, 22, 28, 36, 46]
    assert abs(RB.approx() / P - 1) < 0.02
    assert RB.run(receive_first=False)[1] == 13191865991
