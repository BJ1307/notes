import sys
from fractions import Fraction as F
from math import log, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import redraw as R  # noqa: E402


def test_all():
    assert R.one_switch(0, 20, 5) == (5.0, 10.625)
    c, v = R.unlimited(0, 20, 5)
    assert abs(c - (20 - sqrt(200))) < 1e-12 and abs(v - c - 5) < 1e-12
    t, v = R.one_switch(60000, 160000, 8000)
    assert t == 102000 and abs(v - 118820) < 1e-6
    assert R.unlimited(60000, 160000, 8000) == (120000.0, 128000.0)
    assert R.slot_value(3) == (7, 4)
    rows, U5 = R.slot_escalating()
    assert U5 == F(72, 11) and rows[0][2] == F(1227, 176) and rows[1][1] == F(39, 11)


def test_extensions():
    ms = R.m_switches(0, 20, 5, 8)
    assert ms[0] == (5, F(85, 8)) and ms[1][0] == F(45, 8)
    assert all(ms[i][1] < ms[i + 1][1] < R.unlimited(0, 20, 5)[1] for i in range(7))
    c, V = R.exp_threshold(10, 5)
    assert abs(c - 10 * log(2)) < 1e-12
    ex = lambda rng, n: rng.exponential(10, n)
    assert abs(R.simulate_policy(ex, 5, c, 200000) - V) < 0.06
    un = lambda rng, n: rng.uniform(0, 20, n)
    assert abs(R.simulate_policy(un, 5, R.unlimited(0, 20, 5)[0], 200000) - R.unlimited(0, 20, 5)[1]) < 0.05
