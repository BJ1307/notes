import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import polyrec as R  # noqa: E402

P = 998244353


def modp(fr):
    return fr.numerator % P * pow(fr.denominator % P, P - 2, P) % P


def test_answer_three_ways():
    assert R.lagrange_exact(100, 101) == 0 == R.closed_form(100, 101) == R.by_differences(100)
    for N in range(1, 30):
        a = R.answer(N)
        assert R.lagrange_exact(N, N + 1) == a == R.by_differences(N) == R.closed_form(N, N + 1)
        for k in range(1, N + 1):                       # 公式确实过所有点
            assert R.closed_form(N, k) == Fraction(1, k)
    assert R.closed_form(100, 102) == Fraction(-50, 51)
    assert R.closed_form(10, 0) == R.lagrange_exact(10, 0)


def test_float_is_garbage():
    assert abs(R.float_lagrange(100, 101)) > 1e6
    assert R.vandermonde_cond(100) > 1e100


def test_modp_and_variants():
    for N, X in [(100, 101), (99, 100), (100, 102), (7, 8), (12, 0), (30, -3)]:
        assert R.lagrange_modp(N, X) == R.to_modp(R.lagrange_exact(N, X)) == modp(R.lagrange_exact(N, X))
    for n in range(0, 12):
        xs = list(range(0, n + 1))
        assert R.lagrange_points(xs, [Fraction(k, k + 1) for k in xs], n + 1) == Fraction(n + 1 + (-1) ** (n + 1), n + 2)
        assert R.lagrange_points(xs, [2 ** k for k in xs], n + 1) == 2 ** (n + 1) - 1
    v = abs(float(R.rounded_data(100, 101)))
    assert 1e9 < v < R.amplification(100, 101) * 2.0 ** -53
