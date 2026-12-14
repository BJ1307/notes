"""第 50 题：恒等式、各种写法一致、返回 Python float；考场版 Python 与 C++ 一致。"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import sumab as S  # noqa: E402


def test_small_and_types():
    A = np.array([[1.0, 2], [3, 4]]); B = np.array([[5.0, 6], [7, 8]])
    assert S.sum_matrix_product(A, B) == S.sum_fast(A, B) == S.sum_loops_o1(A.tolist(), B.tolist()) == 134.0
    assert type(S.sum_fast(A, B)) is float
    Ai = np.arange(16).reshape(4, 4); Bi = np.ones((4, 4), dtype=int)
    assert S.sum_fast(Ai, Bi) == S.sum_matrix_product(Ai, Bi) == float((Ai @ Bi).sum())


def test_random_and_nonsquare():
    for n in (1, 3, 50, 400):
        A, B = S.make(n, seed=n)
        e = S.sum_fsum(A, B)
        assert abs(S.sum_fast(A, B) - e) <= 1e-12 * max(1.0, abs(e)) * n
        assert abs(S.sum_matrix_product(A, B) - e) <= 1e-12 * max(1.0, abs(e)) * n
    rng = np.random.default_rng(1)
    A = rng.standard_normal((3, 5)); B = rng.standard_normal((5, 7))      # 一般形状也成立
    assert np.isclose(S.sum_fast(A, B), (A @ B).sum())


def test_cpp():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "sumab.cpp")
    for ln in cpprun.run(exe, "bench 50 300 1200\n").splitlines():
        v = ln.split()
        on, o1 = float(v[11]), float(v[13])
        assert abs(on - o1) < 1e-8
        if v[9] != "nan":
            assert abs(float(v[9]) - on) < 1e-7


def test_exam_python_and_cpp():
    import sumab_exam as E
    exe = cpprun.compile_cpp(HERE.parent / "code" / "sumab_exam.cpp")
    rng = np.random.default_rng(5)
    for n in (1, 2, 3, 10, 40):
        A = rng.integers(-9, 10, (n, n)).astype(float); B = rng.integers(-9, 10, (n, n)).astype(float)
        truth = float((A @ B).sum())                                  # 整数，没有舍入
        got = E.sum_matrix_product(A, B)
        assert type(got) is float and got == truth
        inp = f"{n}\n" + " ".join(map(str, A.ravel())) + "\n" + " ".join(map(str, B.ravel())) + "\n"
        assert float(cpprun.run(exe, inp)) == truth

