import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import pathrace as P  # noqa: E402


def test_exact_values():
    me, opp = P.race(10, 6)
    assert abs(me - 233.7667) < 1e-3 and abs(opp - 181.4098) < 1e-3
    assert abs(P.race(6, 10)[0] - 181.0753) < 1e-3
    assert abs(P.race(6, 4)[0] - 285.9772) < 1e-3 and abs(P.race(4, 6)[0] - 284.4259) < 1e-3
    s, f = P.first_order(4, 6)
    assert abs(s - f) < 1e-9 and abs(s - 1000 / 3.5) < 1e-9


def test_simulation():
    mean, sd = P.simulate(6, 4, 1000, 20000)
    assert abs(mean - 285.98) < 0.3 and 9.5 < sd < 11


def test_extensions():
    for me, opp in ((6, 10), (4, 6), (6, 4)):
        a = P.race(opp, me)[0]
        b = P.race_me_first(me, opp)[0]
        assert 0.2 < b - a < 0.8
    assert P.race_me_first(4, 6)[0] > P.race_me_first(6, 4)[0]          # 你先掷也选 4 面
    for n, m in ((4, 5), (6, 7), (4, 7), (6, 9), (8, 11)):
        a, b = P.pick_rule(n, m)
        assert (a > b) == (m > n + 2)
    for n in (2, 4, 6, 8, 10):
        a, b = P.pick_rule(n, n + 2)
        assert a > b                                                      # 打平时小骰子略好
