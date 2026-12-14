import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT.parents[1] / "shared"))
import bball as B  # noqa: E402


def test_extensions():
    assert abs(B.win_prob(2, "ten") - (0.45 + 0.55 * 0.28)) < 1e-12
    assert abs(B.win_prob(3, "ten") - (0.45 + 0.55 * (0.28 + 0.72 * 0.20))) < 1e-12
    for n in (1, 5, 10, 20):                                       # 一直投 10 对对手二：0.94 的 min(N, 10) 次方
        assert abs(B.fixed_policy(n, "hundred", 0.0, 10) - 0.94 ** min(n, 10)) < 1e-12
    v = [B.win_prob(n, "ten") for n in (5, 10, 20)]
    assert v[0] < v[1] < v[2]                                      # 对手一：投得越多越好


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
