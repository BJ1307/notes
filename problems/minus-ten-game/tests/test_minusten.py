import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import minusten as M  # noqa: E402


def test_strategies():
    assert all(M.worst(M.pair(k))[0] == 0 for k in range(81, 91))
    assert all(M.worst(M.pair(k))[0] < 0 for k in range(1, 81))
    assert M.worst(M.uniform(81, 100))[0] == 0
    assert all(M.against(M.uniform(81, 100), b) > 0 for b in range(1, 81))      # 80 以下都会输
    assert M.against(M.uniform(81, 100), 80) == F(1, 20)
    assert M.worst(M.uniform(80, 100), "small")[0] == 0 and M.worst(M.uniform(82, 100), "large")[0] == 0
    assert all(M.payoff(a, b) == M.circle_relation(a, b) for a in range(81, 101) for b in range(81, 101))
    assert abs(M.lp_value()[0]) < 1e-9


def test_all_optimal():
    # 第 3 问：最优策略里 p_k = p_{k+10}，80 以下概率为 0
    assert all(abs(M.lp_extreme({k: 1, k + 10: -1})) < 1e-9 for k in range(81, 91))
    assert abs(M.lp_extreme({k: 1 for k in range(1, 81)})) < 1e-9
    assert abs(M.lp_extreme({90: 1}) - 0.5) < 1e-9
    p = {}
    for i, w in enumerate([1, 0, 3, 2, 0, 0, 5, 1, 0, 4]):
        if w:
            p[81 + i] = p[91 + i] = F(w, 32)
    assert M.opposite_equal_ok(p)


def test_extensions():
    # 拓展 1：小的赢 / 大的赢时只有均匀
    assert abs(M.lp_extreme({80: 1}, "small") - 1 / 21) < 1e-9 and abs(-M.lp_extreme({80: -1}, "small") - 1 / 21) < 1e-9
    assert abs(M.lp_extreme({82: 1}, "large") - 1 / 19) < 1e-9
    assert M.against(M.uniform(80, 100), 79, "small") == F(1, 21)
    # 拓展 2：对 {k, k + d} 的范围
    for d in (1, 2, 5, 10, 20, 30, 50, 60, 90):
        assert M.pair_range(d) == list(range(max(1, 101 - 2 * d), 101 - d))
    odd = {a: F(1, 41) for a in list(range(1, 42, 2)) + list(range(62, 101, 2))}
    assert M.worst_general(odd, "tie", 60) == 0
    # 拓展 3：对手乱选
    assert all(M.vs_naive(a) == F(2 * a - 101, 100) for a in range(12, 91))
    assert all(M.vs_naive(a) == F(4, 5) for a in range(91, 101))
    assert max(M.vs_naive(a) for a in range(1, 101)) == F(4, 5)
