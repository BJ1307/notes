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


def test_tails_reject_and_correlation():
    import math
    import random
    t4, n4 = G.clt12_tail(4)
    assert abs(t4 - (4096 - 12) / math.factorial(12)) < 1e-15
    t5, n5 = G.clt12_tail(5)
    assert abs(t5 - 1 / math.factorial(12)) < 1e-18 and n5 / t5 > 100
    xs, per = G.sample("exp_reject", 60000, 3)
    s = G.summary(xs)
    assert abs(s["方差"] - 1) < 0.03 and s["KS 距离"] < 0.01
    assert abs(per - (2 / math.sqrt(math.pi / (2 * math.e)) + 1)) < 0.05
    rng = random.Random(4)
    pairs = [G.correlated_pair(rng, 0.6) for _ in range(60000)]
    mx = sum(a for a, _ in pairs) / len(pairs); my = sum(b for _, b in pairs) / len(pairs)
    cov = sum((a - mx) * (b - my) for a, b in pairs) / len(pairs)
    assert abs(cov - 0.6) < 0.02
