import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import giftsteal as G  # noqa: E402


def test_threshold_and_value():
    t = G.threshold()
    assert G.p2_steal(t) == G.p2_draw(t) == F(75, 2)
    assert all(G.p2_steal(v) >= G.p2_draw(v) for v in range(38, 101))
    assert all(G.p2_steal(v) < G.p2_draw(v) for v in range(0, 37))
    assert G.p2_steal(90) == 54 and G.p2_draw(90) == F(91, 2) and G.p2_steal(80) == 56 and G.p2_draw(80) == 42
    assert G.p2_value() == F(4475, 96) and G.p3_value() == F(425, 6)
    sim = G.simulate(200000)
    assert abs(sim[1] - float(G.p2_value())) < 0.3 and abs(sim[2] - float(G.p3_value())) < 0.3


def test_extensions():
    rng = np.random.default_rng(1)
    W = rng.uniform(0, 100, 1_000_000)
    for v in (20, 37.5, 45, 80):
        s, d = G.general_options(v, W, 50)
        assert abs(s - float(G.p2_steal(v))) < 0.15 and abs(d - float(G.p2_draw(v))) < 0.15
    E = rng.exponential(50, 1_000_000)
    assert abs(np.mean(np.minimum(E, 50)) - 50 * (1 - np.exp(-1))) < 0.1
    for v in (60, 120, 200):
        s, d = G.general_options(v, E, 50)
        assert s > d
    g, s, d, tot = G.four_players(150)
    assert abs(tot[3] - float(G.p4_value())) < 0.02 and G.p4_value() == F(1225, 16)
    assert 32.3 < G.four_threshold(150) < 32.8
