import sys
from fractions import Fraction as F
from math import pi, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import noodles as N  # noqa: E402


def test_formula():
    e = float(N.expected_loops(50))
    assert abs(e - 2.937774848) < 1e-6 and abs(N.approx(50) - e) < 0.01
    assert N.expected_loops(2) == F(4, 3)
    d = N.distribution(50)
    assert abs(sum(d) - 1) < 1e-12 and abs(sum(j * p for j, p in enumerate(d)) - e) < 1e-9
    assert max(range(len(d)), key=d.__getitem__) == 3
    assert abs(float(N.variance_loops(50)) - 1.70907) < 1e-4
    assert abs(N.simulate(50, 4000) - e) < 0.1


def test_extensions():
    assert N.loops_of_size(50, 1) == F(50, 99) and N.loops_of_size(50, 2) == F(2450, 9603)
    assert sum(N.loops_of_size(50, L) for L in range(1, 51)) == N.expected_loops(50)
    assert sum(L * N.loops_of_size(50, L) for L in range(1, 51)) == 50
    assert N.loops_of_size(50, 50) == N.one_loop_prob(50)
    assert abs(float(N.one_loop_prob(50)) - N.distribution(50)[1]) < 1e-12
    assert abs(float(N.one_loop_prob(50)) - sqrt(pi / 200)) < 0.001
    sim = N.loop_sizes_sim(30, 4000)
    assert abs(sim[1] - float(N.loops_of_size(30, 1))) < 0.05
