import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT.parents[1] / "shared"))
import bball as B  # noqa: E402
import cpprun  # noqa: E402


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(ROOT / "cpp" / "bball.cpp")
    for N, tie in ((10, 0.0), (5, 0.5)):
        out = subprocess.run([str(exe), str(N), str(tie)], capture_output=True, text=True, check=True).stdout.split()
        assert abs(float(out[1]) - B.win_prob(N, "ten", tie)) < 1e-9
        assert abs(float(out[3]) - B.win_prob(N, "hundred", tie)) < 1e-9


def test_opponent_one():
    w, lead = B.candidate_vs_ten(10, 0.0)
    assert abs(w - B.win_prob(10, "ten", 0.0)) < 1e-9                    # 候选策略就是最优的
    assert abs(lead[-1] - (1 - 0.55 * 0.72 * 0.80 * 0.85)) < 1e-12
    assert B.fixed_policy(10, "ten", 0.0, 10) == 0.0 and B.win_prob(10, "ten", 1.0) == 1.0


def test_opponent_two_and_last_throw():
    assert abs(B.fixed_policy(10, "hundred", 0.0, 10) - 0.94 ** 10) < 1e-12
    assert B.win_prob(10, "hundred", 0.0) > B.win_prob(10, "hundred", 0.0, first=True)   # 后手的信息有价值
    best = lambda d, tie: max(B.last_throw(d, tie), key=lambda x: x[2])[0]             # noqa: E731
    assert best(15, 0) == 20 and best(35, 0) == 40 and best(50, 0) == 100 and best(50, 0.5) == 50 and best(20, 0.5) == 30
