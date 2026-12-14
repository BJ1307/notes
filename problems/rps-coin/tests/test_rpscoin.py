import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import rpscoin as R  # noqa: E402


def test_value():
    v, p, q = R.exact_half()
    assert v == F(1, 6)
    assert min(R.payoff(p, [int(j == k) for j in range(3)]) for k in range(3)) == F(1, 6)   # 你保证 1/6
    assert max(R.payoff([int(j == k) for j in range(3)], q) for k in range(3)) == F(1, 6)   # 对手保证不超过 1/6
    for h, exp in ((0.2, 0.0), (0.5, 1 / 6), (0.6, 0.6 - 1 / 3), (0.8, 0.6), (1.0, 1.0)):
        assert abs(R.value_lp(h)[0] - exp) < 1e-9


def test_extensions():
    # 拓展 1：分段公式和线性规划一致
    for h in (0.1, 0.3, 0.4, 0.5, 0.6, 0.7, 0.9, 1.0):
        assert abs(R.value_lp(h)[0] - float(R.value_formula(F(h).limit_denominator(100)))) < 1e-9
    assert R.value_formula(F(1, 2)) == F(1, 6)
    # 拓展 2：正面只是不能出剪刀
    for h in (0.5, 0.6, 2 / 3, 0.7, 0.8, 0.9, 1.0):
        assert abs(R.value_forced_set(h, [0, 1]) - float(R.value_no_scissors_formula(F(h).limit_denominator(100)))) < 1e-7
    assert abs(R.value_forced_set(0.5, [0]) - 1 / 6) < 1e-9
    # 第 3 问：对手反面均匀出，你全出布赚 1/2
    uni = [F(2, 3), F(1, 6), F(1, 6)]
    assert sum(uni[j] * R.A[1][j] for j in range(3)) == F(1, 2)
