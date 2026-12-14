import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import queues as Q  # noqa: E402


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


def test_extensions():
    for r in (1, 2, 3):                                       # 第二队快 r 倍：分界满足 (n+1-2r)/(2r+1) < s ≤ (n+2)/(2r+1)
        s = Q.faster_queue(100, r)[0]
        assert (101 - 2 * r) / (2 * r + 1) < s <= 102 / (2 * r + 1)
    for n in (40, 60, 100, 120, 1000):                        # 失败排到最后：分界和第 1 问一样（3s > n−1 且 3s ≤ n+2）
        assert Q.half_success(n, fail="back") == Q.main_problem(n)
