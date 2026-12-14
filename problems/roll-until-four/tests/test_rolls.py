import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import rolls as R  # noqa: E402


def test_values():
    assert R.emax() == F(31, 6)
    assert R.dist() == {4: F(1, 3), 5: F(1, 6), 6: F(1, 2)}
    for n in range(2, 12):
        for t in range(1, n + 1):
            assert R.emax(n, t) == R.emax_chain(n, t)
    assert R.rolls_given_even() == F(3, 2)
    m, k = R.simulate(100_000, seed=2)
    assert abs(m - 31 / 6) < 0.02 and abs(k - 1.5) < 0.03


def test_extensions():
    # 拓展 1：最小值的期望是调和数 H_t
    assert R.emin_chain() == F(25, 12) == R.emin_formula(4)
    for n, t in ((10, 6), (8, 3), (6, 1)):
        assert R.emin_chain(n, t) == R.emin_formula(t)
    # 拓展 2：不同点数个数 (n + 1)/2
    for n, t in ((6, 4), (6, 1), (10, 3), (4, 4)):
        assert R.distinct_chain(n, t) == F(n + 1, 2)
    # 背景 3：固定 6 次的最大值期望约 5.56
    assert abs(6 - sum((m / 6) ** 6 for m in range(1, 6)) - 5.5603) < 1e-4
