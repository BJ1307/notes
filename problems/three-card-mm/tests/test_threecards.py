import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import threecards as T  # noqa: E402


def test_single_and_exploit():
    for real in (True, False):
        best, ms, _ = T.single_quote_best(real)
        assert best == F(-5, 2)
    assert T.exploit_mean(True) == F(33, 10) and T.exploit_mean(False) == F(12, 5)
    d = T.search_depths()
    assert max(d.values()) == 4 and F(sum(d.values()), 10) == F(17, 5)


def test_one_shot():
    real, m1 = T.one_shot_sequential(True)
    assert abs(float(real) + 5.36) < 1e-5 and abs(float(m1) - 16) < 1e-5
    integer, _ = T.one_shot_sequential(False)
    assert integer == F(-727, 125)


def test_sample_rounds():
    tot, log = T.play([3, 10, 6], 6, True, "learn")
    assert abs(float(tot) - 25) < 1e-4 and [float(m) for _, i, m, _, _ in log[:3]] == [16.5, 16.5, 16.5]
    tot, _ = T.play([2, 1, 1], 6, True, "hybrid")
    assert abs(float(tot) - 59) < 1e-4



def test_curve():
    c = T.simulate_curve(4, True, "learn", games=200, seed=3)
    assert abs(c[0] + 7.5) < 1.2
    g = T.simulate_curve(1, True, "greedy", games=400, seed=4)
    assert abs(g[0] + 5.36) < 1.0
