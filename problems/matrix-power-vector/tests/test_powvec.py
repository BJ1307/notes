"""第 49 题：各方法与原写法一致、k = 0、乘法次数、特征分解的失败例子；C++ 一致。"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import powvec as P  # noqa: E402


def test_all_methods_match_original():
    A, x = P.test_matrix(30, seed=3)
    for k in [0, 1, 2, 3, 5, 8, 13, 64, 100]:
        ref = P.matrix_power_vector(A, x, k)
        for f in (P.power_matvec, P.power_squaring, P.power_auto, P.power_numpy):
            y = f(A, x, k)
            assert y.shape == ref.shape == (30, 1) and y.dtype == np.float64
            assert np.allclose(y, ref, rtol=1e-10, atol=1e-12)


def test_k_zero_and_errors():
    A = np.arange(9).reshape(3, 3)                      # 整数矩阵也行，结果是浮点
    x = np.array([[1], [2], [3]])
    for f in (P.power_matvec, P.power_squaring):
        y = f(A, x, 0)
        assert y.dtype == np.float64 and np.array_equal(y, x.astype(float))
        y[0, 0] = 99
        assert x[0, 0] == 1                              # 返回的是副本
        with pytest.raises(ValueError):
            f(A, x, -1)


def test_counts():
    A, x = P.test_matrix(10)
    for k in [1, 2, 7, 8, 1000, 1023, 1024]:
        c = {}
        P.power_squaring(A, x, k, c)
        assert c["mm"] == k.bit_length() - 1 and c["mv"] == bin(k).count("1")
        assert P.cost_squaring(10, k) == c["mm"] * 1000 + c["mv"] * 100


def test_eig_fails_on_nearly_defective():
    A, x = P.test_matrix(40)
    assert np.allclose(P.power_eig(A, x, 50), P.power_squaring(A, x, 50), rtol=1e-8, atol=1e-10)
    B = P.nearly_defective(6); xb = np.ones((6, 1))
    exact = P.power_squaring(B, xb, 5)
    assert np.abs(P.power_eig(B, xb, 5) - exact).max() > 1e3 * np.abs(exact).max()


def test_cpp():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "powvec.cpp")
    out = cpprun.run(exe, "check 40 37\n").split()
    d = dict(zip(out[0::2], out[1::2]))
    assert int(d["matvec_mults"]) == 37 * 1600 and int(d["squaring_mm"]) == 5 and int(d["squaring_mv"]) == 3
    assert float(d["diff"]) < 1e-12 and float(d["diff_original"]) < 1e-12
    assert float(cpprun.run(exe, "check 20 0\n").split()[-1]) == 0.0
