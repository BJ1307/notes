"""第 49 题考场版：Python 和 C++ 都和 matrix_power 一致；k = 0；斐波那契的精确值。"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import powvec_exam as E  # noqa: E402


def test_exam_python_and_cpp():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "powvec_exam.cpp")
    rng = np.random.default_rng(0)
    for n, k in ((1, 0), (2, 1), (3, 5), (4, 37), (5, 1000), (6, 3), (3, 200)):
        A = rng.standard_normal((n, n)) / np.sqrt(n) * 0.9
        x = rng.standard_normal((n, 1))
        want = np.linalg.matrix_power(A, k) @ x
        y = E.matrix_power_vector(A, x, k)
        assert y.shape == (n, 1) and np.allclose(y, want, rtol=1e-9, atol=1e-12)
        inp = f"{n} {k}\n" + " ".join(f"{v:.17g}" for v in A.ravel()) + "\n" + " ".join(f"{v:.17g}" for v in x.ravel())
        got = np.array(cpprun.run(exe, inp).split(), float)
        assert np.allclose(got, want.ravel(), rtol=1e-9, atol=1e-12)
    fib = np.array([[1, 1], [1, 0]]); x0 = np.array([[1], [0]])
    assert E.matrix_power_vector(fib, x0, 13).ravel().tolist() == [377.0, 233.0]
    y0 = E.matrix_power_vector(fib, x0, 0)
    assert y0.dtype == float and y0.ravel().tolist() == [1.0, 0.0]
    with pytest.raises(ValueError):
        E.matrix_power_vector(fib, x0, -1)
