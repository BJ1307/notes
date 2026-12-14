import sys
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import optimal as O  # noqa: E402


def test_optimum_is_sqrt21_minus_3():
    xs = O.best_bet(3, 7, 0.5)
    assert abs(xs - (sqrt(21) - 3)) < 1e-12 and abs(O.best_ev(3, 7, 0.5) - (5 - sqrt(21))) < 1e-12
    grid = max((O.ev(k / 10000, 3, 7, 0.5), k / 10000) for k in range(1, 60000))
    assert abs(grid[1] - xs) < 1e-3 and abs(O.ev(xs, 3, 7, 0.5) - O.best_ev(3, 7, 0.5)) < 1e-12
    assert abs(O.ev(1.5, 3, 7, 0.5) - 5 / 12) < 1e-12


def test_log_symmetry():
    # 期望作为“押完后的 A 池 u”的函数，在 log u 上关于 √21 对称；u = 3 和 u = 7 时为 0
    for t in (0.05, 0.2, 0.5, 1.0):
        u1, u2 = sqrt(21) * 2.718281828 ** t, sqrt(21) / 2.718281828 ** t
        assert abs(O.ev(u1 - 3, 3, 7, 0.5) - O.ev(u2 - 3, 3, 7, 0.5)) < 1e-9
    assert abs(O.ev(4, 3, 7, 0.5)) < 1e-12


def test_newcomer_vs_holder_at_150():
    assert abs(O.newcomer_marginal(4.5, 7, 0.5) - 5 / 18) < 1e-12
    assert abs(O.holder_marginal(1.5, 3, 7, 0.5) - 1 / 54) < 1e-12
    assert abs(O.dilution(1.5, 4.5, 7, 0.5) - 7 / 27) < 1e-12
    h = 1e-6
    for x in (0.5, 1.5, 3.0):
        num = (O.ev(x + h, 3, 7, 0.5) - O.ev(x - h, 3, 7, 0.5)) / (2 * h)
        assert abs(num - O.holder_marginal(x, 3, 7, 0.5)) < 1e-6
    assert abs(O.best_bet(4.5, 7, 0.5) - (sqrt(31.5) - 4.5)) < 1e-12
    assert O.newcomer_marginal(3 + sqrt(21) - 3, 7, 0.5) > 0     # 就算已经押到最优，新人仍然该押


def test_entry_hurts_incumbent_and_cournot():
    y = O.best_bet(4.5, 7, 0.5)
    assert O.ev_after_entry(1.5, y, 3, 7, 0.5) < O.ev(1.5, 3, 7, 0.5)
    e1 = O.cournot(1, 3, 7, 0.5)
    assert abs(e1[1] - (sqrt(21) - 3)) < 1e-12
    prev = e1
    for n in (2, 3, 5, 10, 100, 10000):
        cur = O.cournot(n, 3, 7, 0.5)
        assert cur[1] > prev[1] and cur[3] < prev[3] and cur[1] < 4
        x, X = cur[0], cur[1]
        h = 1e-6       # 均衡：给定别人，每个人的一阶条件为 0
        f = lambda z: 0.5 * z * 7 / (3 + X - x + z) - 0.5 * z  # noqa: E731
        assert abs((f(x + h) - f(x - h)) / (2 * h)) < 1e-6
        prev = cur
    assert abs(O.cournot(10000, 3, 7, 0.5)[1] - 4) < 1e-2


def test_geometric_mean_and_newcomer():
    import math
    assert abs(O.best_bet(3, 7, 0.5) - (math.sqrt(21) - 3)) < 1e-12
    assert abs(O.best_bet(3, 5, 0.5) - (math.sqrt(15) - 3)) < 1e-12
    assert abs(O.best_ev(3, 5, 0.5) - (4 - math.sqrt(15))) < 1e-12
    assert abs(O.holder_marginal(1.5, 3, 7, 0.5) - 1 / 54) < 1e-12
    assert abs(O.newcomer_marginal(4.5, 7, 0.5) - 5 / 18) < 1e-12
    assert abs(O.cournot(2, 3, 7, 0.5)[1] - ((7 + math.sqrt(217)) / 4 - 3)) < 1e-9
