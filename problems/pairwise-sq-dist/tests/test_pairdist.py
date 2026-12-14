"""第 51 题：恒等式、各种写法一致、均值不为 0 和大偏移时的表现；考场版 Python 与 C++ 一致。"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import pairdist as P  # noqa: E402


def test_small_example_and_edge_cases():
    X = np.array([[1.0, 2.0], [-1.0, 0.0], [0.0, -2.0]])
    for f in (P.sum_pairwise_squared_distances, P.brute_matrix, P.fast_identity, P.fast_centered, P.fast_assume_zero_mean):
        assert f(X) == 60.0
    assert P.fast_centered(np.zeros((0, 3))) == 0.0
    assert P.fast_centered(np.ones((1, 4))) == 0.0                          # 只有一个样本：只有自己和自己
    assert type(P.fast_centered(X)) is float


def test_random_against_exact():
    for N, d, seed in [(2, 1, 0), (17, 3, 1), (300, 5, 2)]:
        X = P.make(N, d, seed)
        e = P.exact_fsum(X)
        for f in (P.sum_pairwise_squared_distances, P.fast_identity, P.fast_centered, P.fast_assume_zero_mean):
            assert abs(f(X) - e) <= 1e-12 * e
        assert abs(P.fast_centered(X, block=7) - e) <= 1e-12 * e              # 分块不影响结果


def test_mean_not_zero_and_offset():
    X = P.make(200, 4, 3, demean=False) + 0.1                                # 均值并不为 0
    e = P.exact_fsum(X)
    assert abs(P.fast_centered(X) - e) <= 1e-12 * e and abs(P.fast_identity(X) - e) <= 1e-10 * e
    assert P.fast_assume_zero_mean(X) > e * 1.005                            # 忽略均值项会多算
    Y = P.make(300, 5, offset=1e6)
    ey = P.exact_fsum(Y)
    assert abs(P.fast_centered(Y) - ey) <= 1e-10 * ey
    assert abs(P.fast_identity(Y) - ey) > 1e-5 * ey                          # 不减均值的恒等式丢精度


def test_cpp():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "pairdist.cpp")
    assert cpprun.run(exe, "example\n").split()[1] == "60.000000"
    v = cpprun.run(exe, "bench 400 8\n").split()
    assert abs(float(v[9]) - float(v[11])) <= 1e-9 * float(v[9])
    o = cpprun.run(exe, "offset 300 4 1e6\n").split()
    assert float(o[5]) < 1e-12 and float(o[7]) > 1e-6


def test_exam_python_and_cpp():
    import pairdist_exam as E
    exe = cpprun.compile_cpp(HERE.parent / "code" / "pairdist_exam.cpp")
    rng = np.random.default_rng(8)
    for N, d in [(0, 3), (1, 2), (3, 2), (17, 4), (200, 5)]:
        X = rng.integers(-9, 10, (N, d)).astype(float)
        truth = sum(float(((X[i] - X[j]) ** 2).sum()) for i in range(N) for j in range(N))
        assert abs(E.sum_pairwise_squared_distances(X) - truth) <= 1e-12 * max(1.0, truth)
        assert abs(E.sum_pairwise_squared_distances(X, block=3) - truth) <= 1e-12 * max(1.0, truth)
        inp = f"{N} {d}\n" + " ".join(map(str, X.ravel())) + "\n"
        assert abs(float(cpprun.run(exe, inp)) - truth) <= 1e-12 * max(1.0, truth)
    Y = P.make(300, 5, offset=1e6)
    assert abs(E.sum_pairwise_squared_distances(Y) - P.exact_fsum(Y)) <= 1e-10 * P.exact_fsum(Y)

