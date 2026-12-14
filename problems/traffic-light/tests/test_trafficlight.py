import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import trafficlight as T  # noqa: E402


def test_formulas():
    assert T.stop_prob("green") == F(1, 6) and T.stop_prob("red") == F(1, 2)
    assert T.mean_wait("green") == T.mean_wait("red") == F(1, 8)
    sim = T.simulate(200000)
    assert abs(sim["green"][0] - 1 / 6) < 0.005 and abs(sim["red"][1] - 1 / 8) < 0.005


def test_extensions():
    assert abs(T.equal_wait_d() - 0.5) < 1e-12
    for d in (F(1, 4), F(3, 4)):
        g, r = T.exact_by_d("green", float(d))[1], T.exact_by_d("red", float(d))[1]
        assert abs(g - float(T.mean_wait("green", d=d))) < 1e-4 and abs(r - float(T.mean_wait("red", d=d))) < 1e-4
    assert T.mean_wait("red", d=F(1, 4)) > T.mean_wait("green", d=F(1, 4))
    assert T.mean_wait("red", d=F(3, 4)) < T.mean_wait("green", d=F(3, 4))
    for d in (0.25, 0.5, 1.0, 2.0, 3.0, 3.5):
        for c in ("green", "red"):
            assert abs(T.stop_prob_by_d(c, d) - T.exact_by_d(c, d)[0]) < 1e-4
    assert abs(T.stop_prob_by_d("green", 2) - 1 / 3) < 1e-12 and T.stop_prob_by_d("red", 2) == 0
