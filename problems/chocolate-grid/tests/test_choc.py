import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import choc as C  # noqa: E402


def test_answers():
    d, t = C.distribution(2, 10, 2)
    assert F(t - d[1], t) == F(13, 95)
    d, t = C.distribution(3, 10, 3)
    assert F(d[2], t) == F(7, 145) and d == {1: 3862, 2: 196, 3: 2}
    for n in (4, 6, 9):
        assert C.distribution(3, n, 3)[0][2] == C.count_3xn(n)[0]
        assert C.distribution(2, n, 2)[1] - C.distribution(2, n, 2)[0][1] == C.count_2xn(n)


def test_extensions():
    # 拓展 1：八方向连通
    d, t = C.distribution_general(2, 10, 2, diag=True)
    assert t - d[1] == 8
    for n in (6, 8, 10):
        assert C.distribution_general(3, n, 3, diag=True)[0].get(2, 0) == (n - 2) + 4
    # 拓展 2：圆柱
    assert C.distribution_general(2, 10, 2, wrap=True)[0] == {1: 190}
    for n in (5, 6, 10):
        assert C.distribution_general(3, n, 3, wrap=True)[0].get(2, 0) == 2 * n
    # 原来的四方向和新函数一致
    assert C.distribution_general(3, 10, 3)[0] == C.distribution(3, 10, 3)[0]
