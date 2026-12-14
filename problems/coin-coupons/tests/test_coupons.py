import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import coupons as C  # noqa: E402


def test_values():
    assert C.base_value() == F(55, 2)
    assert C.best_advance() == ([2, 2, 1, 0, 0], F(29, 4))
    assert C.flexible_gain(1) == C.one_coupon_formula() == F(227, 64)
    assert C.flexible_gain(5) > C.best_advance()[1]
    assert abs(float(C.flexible_gain(5)) - 10.6152) < 1e-4
    assert C.infinite_gain() == F(25, 2) and C.how_many_to_buy() == 4
    marg = [float(C.flexible_gain(k) - C.flexible_gain(k - 1)) for k in range(1, 6)]
    assert [round(m, 2) for m in marg] == [3.55, 2.7, 1.98, 1.41, 0.98]


def test_extensions():
    for k in range(1, 7):
        assert C.best_advance(k)[1] <= C.batch_gain(k) <= C.flexible_gain(k)
    assert C.batch_gain(1) == C.flexible_gain(1)
    assert abs(float(C.batch_gain(5)) - 9.3213) < 1e-4
    d = C.needed_dist(200)
    b = C.needed_dist_brute(12)
    assert all(d[n] == b[n] for n in range(13))
    assert sum(q for n, q in d.items() if n <= 4) == F(1, 2)
    assert sum(q for n, q in d.items() if n <= 5) == F(1, 2) + F(126, 1024)
    assert abs(float(sum(n * q for n, q in d.items())) - 5) < 1e-9
