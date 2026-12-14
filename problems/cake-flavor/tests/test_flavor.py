import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import flavor as Fl  # noqa: E402


def test_dp():
    v, e, D = Fl.summary(9, 1)
    assert abs(v - 72) < 1e-9 and abs(e - 1) < 1e-9 and D == 1
    assert Fl.summary(90, 10)[2] == 2 and Fl.summary(900, 100)[2] == 3
    assert Fl.summary(9000, 1000)[2] == 4 and Fl.summary(90000, 10000)[2] == 6
    assert abs(Fl.summary(999, 1)[0] - 9970.02) < 1e-6


def test_lead_rule_and_walk():
    for c, D in [((90, 10), 2), ((900, 100), 3)]:
        dist, eaten, v = Fl.lead_dist(*c)
        assert abs(dist[D] - 1) < 1e-6
        assert abs(v - Fl.summary(*c)[0]) < 1e-6
    err, steps = Fl.walk(2)
    assert abs(err - 1 / 82) < 1e-12 and abs(steps - 2 * 80 / 82 / 0.8) < 1e-12
    assert abs(Fl.lead_dist(90, 10)[1] - steps) < 0.01


def test_extensions():
    assert abs(Fl.summary(6, 4)[0] - 50) < 1e-9 and Fl.summary(6, 4)[1] == 0
    dist, eaten, v = Fl.lead_dist(600, 400, cap=400)
    assert max(dist, key=dist.get) == 8 and 30 < eaten < 40
    vals = {n: Fl.fixed_n(900, 100, n) for n in range(12)}
    assert max(vals, key=vals.get) == 7
    assert all(vals[n] < vals[n - 1] for n in (2, 4, 6, 8, 10))
    assert Fl.summary(900, 100)[0] > 10 * vals[7] + 30
