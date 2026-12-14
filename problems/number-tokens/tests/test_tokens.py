import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import tokens as T  # noqa: E402


def test_example_and_answer():
    assert T.shares([20, 40, 60]) == [30, 20, 51]                   # 题目的例子：0–29、30–49、50–100
    r = T.solve()
    assert T.best_first(r) == ([75], F(1977, 52)) and r[75][2] == [25]
    assert abs(float(r[25][0]) - 37.98) < 0.01


def test_extensions():
    # 拓展 1：最优位置是 3(n − 1)/4，比例接近 3/8
    for n in (21, 41):
        a, v = T.solve_size(n)
        assert a == [3 * (n - 1) // 4] and abs(float(v) / n - 0.375) < 0.011
    assert T.L == 101
    # 拓展 2：同时选，对手各自 U[1/4, 3/4]：中间一段平坦 1/3，外侧是 (x + 5/12)/2
    for x in (0.25, 0.4, 0.5, 0.7):
        assert abs(T.simultaneous_payoff(x, 1000) - 1 / 3) < 1e-4
    for x in (0.0, 0.1, 0.2):
        assert abs(T.simultaneous_payoff(x, 1000) - (x + 5 / 12) / 2) < 1e-4
    # 第 3 问
    assert T.best_first(T.solve(p3="worst")) == ([75], 26) and T.best_first(T.solve(p3="best"))[0] == [25]
