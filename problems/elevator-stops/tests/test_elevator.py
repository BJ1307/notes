import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import elevator as E  # noqa: E402


def test_answers():
    p6 = E.uniform(6)
    assert E.expected_stops(5, 2, p6) == F(27, 25) == E.brute(5, 2, p6)[1]
    p7 = E.uniform(7)
    assert E.expected_stops(4, 2, p7) == F(11, 18) == E.brute(4, 2, p7)[1]
    assert E.expected_stops(4, 2, E.uniform(7, exclude=(4,))) == F(18, 25)
    assert E.together(4, p7) == F(1, 3)


def test_extensions():
    # 拓展 1：方差公式和枚举一致
    assert E.variance_uniform(7, 4, 2) == F(113, 324) == E.brute_variance(4, 2, E.uniform(7))
    for n, f, k in ((6, 5, 2), (10, 7, 4), (8, 6, 3)):
        assert E.variance_uniform(n, f, k) == E.brute_variance(f, k, E.uniform(n))
    # 拓展 2：中途有人叫电梯
    assert E.with_callers(7, 4, 2, F(1, 2)) == F(193, 144) == E.with_callers_brute(7, 4, 2, F(1, 2))
    assert E.with_callers(6, 5, 2, F(1, 3)) == E.with_callers_brute(6, 5, 2, F(1, 3))
    assert E.with_callers(7, 4, 2, F(0)) == F(11, 18)
    # 考官问法：数“下的人”会多算两人同层
    assert 2 * F(3, 5) - F(3, 25) == F(27, 25)
