import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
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


def test_cpp_matches():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "polyrec.cpp"))
    for N, X in [(100, 101), (99, 100), (100, 102), (7, 8), (12, 0), (30, -3)]:
        out = cpprun.run(exe, f"{N} {X}\n").split()
        assert int(out[1]) == modp(R.lagrange_exact(N, X))
        if X == N + 1:
            assert out[3] == out[1]
