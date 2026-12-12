import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import queues as Q  # noqa: E402
import cpprun  # noqa: E402


def test_thresholds():
    assert Q.main_problem() == [34]                           # 第 35–100 位换（66 人）
    assert Q.switch_back(34, 66) == 21                        # 第二队最后 21 人换回，最后 55 / 45
    assert Q.half_success() == [20]                           # 50% 成功：第 21–100 位尝试
    assert Q.half_success(fail="back") == [34]
    assert Q.unlimited() == [29]                              # 无限换：第 30–100 位换（71 人）


def test_simulations_match_formulas():
    # 追问 2：最前面的尝试者的期望位置（公式 20.875）
    assert abs(Q.simulate_half(20, 21, trials=40000) - 20.875) < 0.15
    # 追问 3：两种换法的顺序给出同样的换队者平均位置 2115/71
    for order in ("back", "front"):
        assert abs(Q.simulate_unlimited(29, trials=200, order=order) - 2115 / 71) < 1e-9


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "queues.cpp"))
    for n in (100, 60, 40):
        out = subprocess.run([str(exe), str(n)], capture_output=True, text=True, check=True).stdout.split("\n")
        r = {l.split()[0]: int(l.split()[1]) for l in out if l}
        s = Q.main_problem(n)[0]
        assert r["main"] == s and r["switchback"] == Q.switch_back(s, n - s)
        assert r["half_keep"] == Q.half_success(n)[0] and r["half_back"] == Q.half_success(n, "back")[0]
        assert r["unlimited"] == Q.unlimited(n)[0]
