import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import mice as M  # noqa: E402


def test_formula_and_answers():
    for N in range(2, 30):                                       # 公式和逐轮模拟一致
        for m in range(1, N):
            for mp in range(1, N):
                assert M.win(N, m, mp) == M.play(N, m, mp)[0]
    assert M.best(6) == ([2, 3], 1, 5)
    assert M.best(100) == ([39, 40, 41], 29, 99)
    assert abs(M.limit_measure(0.4) - 0.3) < 1e-4 and M.limit_measure(0.35) < 0.3 and M.limit_measure(0.45) < 0.3


def test_extensions():
    from math import ceil
    from fractions import Fraction as F
    # 拓展 1：你先动时，m ≥ (N − 1)/3 就必赢；少一只，对手分 N − 2m − 1 只就赢你
    for N in (6, 10, 30, 100, 301, 1000):
        m0 = M.first_mover_min_sure(N)
        assert m0 == ceil((N - 1) / 3)
        assert not M.win_first(N, m0 - 1, N - 2 * (m0 - 1) - 1)
    # 拓展 2：每段峰值 (b² − 1)/(b(b² + b − 1))，和数值一致；b = 2 就是 0.3
    assert M.peak(2) == (F(2, 5), F(3, 10))
    for b in range(2, 7):
        x, v = M.peak(b)
        assert abs(M.limit_measure(float(x)) - float(v)) < 1e-4
    # 考官问法：同一轮吃光算平局时，N = 6 的最优胜率 3/5
    def score(N, m, mp):
        A, B = M.ceil_div(N - m, mp), M.ceil_div(N - mp, m)
        return F(1) if B < A else (F(1, 2) if B == A else F(0))
    assert max(sum(score(6, m, mp) for mp in range(1, 6)) for m in range(1, 6)) == 3
    # 39、40、41 的构成：20 + 9、19 + 10、17 + 12
    for m, (a, b) in ((39, (20, 9)), (40, (19, 10)), (41, (17, 12))):
        w = [mp for mp in range(1, 100) if M.win(100, m, mp)]
        assert sum(M.ceil_div(100 - mp, m) == 3 for mp in w) == a and sum(M.ceil_div(100 - mp, m) == 2 for mp in w) == b
