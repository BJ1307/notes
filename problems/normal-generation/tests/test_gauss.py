import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import gauss as G  # noqa: E402


def test_methods():
    for m in ("inverse", "box_muller", "polar", "clt12"):
        xs, per = G.sample(m, 40000, 2)
        s = G.summary(xs)
        assert abs(s["均值"]) < 0.02 and abs(s["方差"] - 1) < 0.03 and s["KS 距离"] < 0.01
    assert abs(G.sample("polar", 40000, 2)[1] - 4 / 3.141592653589793) < 0.02
    t4, n4 = G.clt12_tail(4)
    assert t4 < n4 / 3
