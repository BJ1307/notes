import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cardrps as C  # noqa: E402
import cpprun  # noqa: E402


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


def test_symmetric_and_cpp():
    V, _ = C.solve()
    assert abs(V[(0, 0)] - 50) < 1e-9                                       # 对称：开局 50
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "cardrps.cpp"))
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split("\n")
    assert abs(float(out[0].split()[1]) - 50) < 1e-6
    sym = {"must": "M", "tie": "t", "no": "."}
    for i, a in enumerate(range(10, 30)):
        assert out[1 + i] == "".join(sym[C.classify(V, a, b)] for b in range(30))
