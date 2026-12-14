import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import threeboxes as B  # noqa: E402


def test_values():
    assert B.fixed(3, 2) == F(4, 3)
    assert B.optimal(3)[0] == F(3, 2)
    assert max(B.fixed(3, k) for k in range(1, 10)) == F(4, 3)      # 固定扔几个都不如随时停
    for n in range(1, 30):
        assert B.optimal(n)[0] == B.formula(n)
    assert abs(float(B.formula(2000)) / 2000 - B.limit_ratio()) < 1e-3


def test_capacity_followup():
    o, v, ph, dist = B.capacity_game()
    assert o == v and abs(float(o) - 7.336386698675502) < 1e-12          # 一步向前看就是最优
    assert abs(float(sum(ph)) - 13.45) < 0.01 and abs(float(ph[0]) - 3.44505344) < 1e-8
    assert max(dist, key=dist.get) == (1, 2, 3)
    assert B.capacity_game((1, 1, 1))[0] == F(3, 2)                      # 原题


def test_extensions():
    from math import log
    # 拓展 1：罚 c
    for n, c in ((3, 2), (3, F(1, 2)), (3, 1), (10, 3), (10, F(1, 3)), (20, 2)):
        assert B.optimal_penalty(n, c) == B.penalty_formula(n, c)
    assert B.penalty_formula(3, 2) == 1 and B.penalty_formula(3, F(1, 2)) == F(7, 4)
    assert abs(float(B.penalty_formula(4000, 2)) / 4000 - (1 + 2 * log(2 / 3))) < 1e-3
    # 拓展 2：盲扔，最好扔约 n ln 2 个，和最优只差一个常数
    for n in (3, 10, 30, 100):
        k, v = B.blind_best(n)
        assert abs(k - n * log(2)) <= 1.5 and 0 < B.optimal(n)[0] - v < F(1, 5)
    assert B.blind_best(3) == (2, F(4, 3))

