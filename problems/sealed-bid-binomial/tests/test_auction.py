import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import auction as A  # noqa: E402


def test_main_and_fu1():
    assert A.pure_ne() == [(99, 99), (99, 100), (100, 100)]
    d = {c: F(1, 51) for c in range(50, 101)}
    pay = A.against(d)
    best = max(pay.values())
    assert best == F(650, 51) and [b for b in pay if pay[b] == best] == [74, 75]
    assert A.opp_payoff(74, d) == F(325, 51) and A.opp_payoff(75, d) == F(100, 17)


def test_commitment():
    _, brs, hi, lo = A.respond({0: F(1, 2), 50: F(1, 2)})
    assert brs == [1] and hi == lo == 25                          # 两点：对手唯一最优是报 1
    _, brs, hi, lo = A.respond(A.uniform(0, 86))
    assert brs == [50] and abs(float(lo) - 13.6092) < 1e-4
    v, cs, _ = A.stackelberg_lp()                                  # 线性规划 = 公式上界
    assert cs == 1 and abs(v - float(A.commit_bound(36))) < 1e-6
    _, brs, hi, lo = A.respond(A.indifference(36))
    assert len(brs) == 64 and lo == 0                              # 一样好的报价太多，对手挑坏的你得 0
    _, brs, hi, lo = A.respond(A.indifference(36, F(1, 1000)))
    assert brs == [1] and float(lo) > 36.7                         # 稍微改一点就能唯一，几乎达到上界


def test_followups_round3():
    assert A.vs_uniform(1, 100) == (50, 25) and A.vs_uniform(1, 200) == (50, F(25, 2))
    assert A.vs_uniform(1, 100, 2) == (67, F(148137, 10000))
    assert [A.informed(n, 99) for n in range(1, 8)] == [F(1, 4), 0, F(1, 8), F(-1, 16), F(1, 32), F(-1, 8), F(-3, 64)]
    assert A.informed(10, 99) == F(-244, 1024) and A.informed_best(10) == (95, 0)
    assert A.informed_best(10, strict=True) == (98, F(142, 1024))
    assert A.smallest_n() == (2, 4, 6)


def test_extensions():
    # 拓展 1：k 个对手，整数最优 = 公式（k = 3、4 时公式给整数）
    assert A.k_opponents(3)[:2] == (75, F(675, 64)) and A.k_opponents(4)[:2] == (80, F(1024, 125))
    for k in range(1, 8):
        a, v, ac, vc = A.k_opponents(k)
        assert abs(a - ac) <= 1 and v <= vc
    # 拓展 2：同价算对手的
    assert A.pure_ne("opp") == [(99, 99), (100, 99), (100, 100)]
    assert all(A.you(b, c, "opp") == 0 for b, c in A.pure_ne("opp"))     # 同时报价你永远赚 0
    lo, x, y, brs = A.best_two_point("opp")[1]
    assert (lo, x, y, brs) == (F(49, 2), 0, 51, [0])
    vals = {K: A.commit_bound_opp(K) for K in range(30, 45)}
    assert max(vals, key=vals.get) == 37 and abs(float(vals[37]) - 36.4743) < 1e-4
    v, cs, _ = A.stackelberg_lp("opp")
    assert cs == 0 and abs(v - float(vals[37])) < 1e-6
    # 第 1 问：可合理化的报价是 0 到 100
    ra, rb = A.rationalizable()
    assert ra == list(range(0, 101)) and rb == list(range(0, 101))

