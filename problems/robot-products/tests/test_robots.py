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


def test_bracket_and_variants():
    lo, hi = RB.bracket()
    assert lo < 16489832513 < hi
    R3, P3, _ = RB.run(k=3)
    assert P3 == 8632220486916 and abs(RB.approx_k(3) / P3 - 1) < 0.01
    assert abs(RB.approx_k(4) - RB.approx()) < 1e-3 * RB.approx()
    hist = RB.run()[2]
    assert [t + 1 for t, h in enumerate(hist) if h[2] > 1e9][0] == 88
