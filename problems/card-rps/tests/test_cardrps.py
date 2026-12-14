import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cardrps as C  # noqa: E402


def test_stage_logic():
    # 每张牌只有一份：2 张对 1 张，2 张的一方赢；1 对 1 看克制；没牌输
    assert C.rps(frozenset({0, 2}), frozenset({1})) == C.WIN
    assert C.rps(frozenset({0}), frozenset({1})) == C.LOSE
    assert C.rps(frozenset(), frozenset()) == C.TIE
    for a in range(10, 30):
        for b in range(30):
            v = C.trigger_value(a, b)
            assert abs(v - 100 * C.trigger_win_prob(a, b)) < 1e-9          # 搜索 = 公式
            assert abs(v - C.trigger_value(a, b, first="trigger")) < 1e-9   # 第二阶段谁先买都一样
            assert C.sure_win(a, b) == (abs(v - 100) < 1e-9)


def test_symmetric_and_decisions():
    V, _ = C.solve()
    assert abs(V[(0, 0)] - 50) < 1e-9                                       # 对称：开局 50
    assert C.classify(V, 10, 5) == "must" and C.classify(V, 10, 6) == "must" and C.classify(V, 10, 7) == "no"
    assert C.classify(V, 20, 14) == "must" and C.classify(V, 20, 13) == "tie"


def test_extensions():
    V0, _ = C.solve(F=0)
    W = C.forward(V0, F=0)
    assert abs(sum(q for (a, b, m), q in W["where"].items() if max(a, b) == 10) - 1) < 1e-9   # F = 0：都在 10 点触发
    for p in (0.55, 0.6):
        V, _ = C.solve(p=p, F=0)
        assert abs(V[(0, 0)] - 100 * C.race(10, p)) < 1e-9                  # F = 0 就是先到 10 分
        V5, _ = C.solve(p=p)
        assert 100 * C.race(10, p) < V5[(0, 0)] < 100 * C.race(20, p)
