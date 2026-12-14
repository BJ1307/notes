import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import sorting as S  # noqa: E402


def test_exact_and_numeric():
    P, cuts = S.exact_probs(6)
    assert P[2] == F(3, 4) and P[3] == F(377, 726) == S.exact_p3()
    assert cuts[3][1] == F(3, 11) and cuts[4][2] == F(1, 2)
    Pn, _ = S.win_probs(8, grid=100001)
    assert all(abs(float(P[n]) - Pn[n]) < 1e-8 for n in range(2, 7))
    ev = [n * n * Pn[n] for n in range(1, 9)]
    assert max(range(1, 9), key=lambda n: ev[n - 1]) == 5 and 5.5 < max(ev) < 5.6


def test_simulation():
    P, _ = S.exact_probs(6)
    Pf = [float(x) for x in P]
    assert abs(S.simulate(4, Pf, games=20000, seed=3) - Pf[4]) < 0.015


def test_n5_positions():
    P, _ = S.exact_probs(5)
    Pf = [float(x) for x in P]
    assert abs(S.value([(0, 0.1), (3, 0.8), (0, 0.1)], Pf) - 0.8 ** 3 * 377 / 726) < 1e-12
    vals = [S.value([(k - 1, 0.5), (5 - k, 0.5)], Pf) for k in range(1, 6)]
    assert max(vals) == vals[2] == 27 / 128


def test_walkthrough():
    PEX, _ = S.exact_probs(6)
    P = [float(p) for p in PEX]
    rows = S.walkthrough(5, [0.197, 0.769, 0.733], P)
    assert [r[2] for r in rows] == [2, 4, 3]
    assert abs(rows[1][3] - 6 * 0.197 * 0.572 * 0.231) < 1e-9
    assert abs(rows[2][3] - 2 * 0.197 * 0.231) < 1e-9 and len(rows[2][1]) == 1
    assert abs(dict(rows[1][1])[5] - 3 * 0.197 * 0.572 ** 2 * 0.75) < 1e-9


def test_extensions():
    import math
    from fractions import Fraction as F
    P, _ = S.exact_probs(6)
    PF = [float(x) for x in P]
    assert S.prop_exact_3() == F(83, 162)
    assert abs(S.simulate_rule(3, PF, "prop", 40000) - 83 / 162) < 0.01
    assert S.simulate_rule(5, PF, "prop", 40000, seed=5) < PF[5]
    e = S.simulate_rule(5, PF, "opt", 40000, sampler=lambda r: r.exponential(1.0), cdf=lambda x: 1 - math.exp(-x))
    assert abs(e - PF[5]) < 0.01
