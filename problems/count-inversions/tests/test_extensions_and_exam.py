import random
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import extensions as E  # noqa: E402
import inversions_bit_exam as B  # noqa: E402
import inversions_exam as X  # noqa: E402


def _cases():
    rng = random.Random(3)
    out = [[], [1], [2, 1], [1, 1, 1], [2, 4, 1, 3, 5], [5, 3, 8, 1, 6, 2, 7, 4], list(range(30, 0, -1))]
    out += [[rng.randint(-5, 5) for _ in range(rng.randint(0, 30))] for _ in range(300)]
    return out


def test_exam_python_and_cpp():
    exes = [cpprun.compile_cpp(HERE.parent / "code" / f) for f in ("inversions_exam.cpp", "inversions_bit_exam.cpp")]
    for a in _cases():
        want = E.brute(a)
        assert X.count_inversions(a) == want and B.count_inversions_bit(a) == want
        for exe in exes:
            assert int(cpprun.run(exe, " ".join(map(str, a)) + "\n")) == want


def test_cpp_exam_overflow():
    n = 100_000
    inp = " ".join(map(str, range(n, 0, -1))) + "\n"
    for f in ("inversions_exam.cpp", "inversions_bit_exam.cpp"):
        assert int(cpprun.run(cpprun.compile_cpp(HERE.parent / "code" / f), inp)) == n * (n - 1) // 2


def test_extensions():
    for n in range(2, 7):
        mean, var = E.perm_inversion_moments(n)
        assert mean == Fraction(n * (n - 1), 4) and var == Fraction(n * (n - 1) * (2 * n + 5), 72)
    tau, D = E.kendall_tau([1, 2, 3], [2, 1, 3])
    assert D == 1 and abs(tau - 1 / 3) < 1e-15
    rng = random.Random(5)
    for a in _cases():
        assert E.reverse_pairs(a) == E.brute(a, lambda x, y: x > 2 * y)
        assert E.count_smaller_right(a) == [sum(a[j] < a[i] for j in range(i + 1, len(a))) for i in range(len(a))]
        assert sum(E.count_smaller_right(a)) == E.count_inversions_bottom_up(a) == E.brute(a)
    from scipy.stats import kendalltau
    for _ in range(50):
        n = rng.randint(3, 60)
        x, y = rng.sample(range(1000), n), rng.sample(range(1000), n)
        assert abs(E.kendall_tau(x, y)[0] - kendalltau(x, y).statistic) < 1e-12
