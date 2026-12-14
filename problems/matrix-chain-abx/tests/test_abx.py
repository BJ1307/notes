"""第 48 题：两种顺序结果一致、乘法次数公式、连乘动态规划；考场版 Python 与 C++ 一致。"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import abx  # noqa: E402


def test_same_result_and_shape():
    for n in (1, 2, 5, 50, 300):
        A, B, X = abx.make(n, seed=n)
        y1, y2 = abx.matrix_matrix_vector(A, B, X), abx.matrix_matrix_vector_fast(A, B, X)
        assert y1.shape == y2.shape == (n, 1)
        assert np.allclose(y1, y2, rtol=1e-12, atol=1e-12)
        assert np.allclose(np.linalg.multi_dot([A, B, X]), y2)


def test_costs_and_loop_counts():
    c = abx.costs(10)
    assert c["left_mults"] == 1100 and c["right_mults"] == 200 and c["left_temp"] == 100 and c["right_temp"] == 10
    A, B, X = (m.tolist() for m in abx.make(6))
    AB, k1 = abx.matmul_loops(A, B)
    _, k2 = abx.matmul_loops(AB, X)
    BX, k3 = abx.matmul_loops(B, X)
    _, k4 = abx.matmul_loops(A, BX)
    assert k1 + k2 == 6 ** 3 + 6 ** 2 and k3 + k4 == 2 * 6 ** 2
    many = abx.costs(100, k=100)
    assert many["left_mults"] == many["right_mults"]                 # k = n 时两种顺序一样贵


def test_chain_order():
    assert abx.chain_order([10, 30, 5, 60]) == (4500, "((A @ B) @ C)")
    assert abx.chain_order([30, 35, 15, 5, 10, 20, 25])[0] == 15125   # 《算法导论》15.2 节的例子
    assert abx.chain_order([8, 8, 8, 1]) == (128, "(A @ (B @ C))")


def test_cpp():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "abx.cpp")
    out = cpprun.run(exe, "bench 50 120\n").split()
    assert int(out[out.index("left_mults") + 1]) == 50 ** 3 + 50 ** 2
    assert float(out[out.index("rel") + 1]) < 1e-12
    low = cpprun.run(exe, "lowmem 60\n").split()
    assert float(low[-1]) < 1e-12
    assert out[1] == "50"


def test_exam_python_and_cpp():
    import abx_exam as E
    exe = cpprun.compile_cpp(HERE.parent / "code" / "abx_exam.cpp")
    rng = np.random.default_rng(3)
    for n in (1, 2, 3, 7, 20):
        A, B = rng.integers(-5, 6, (n, n)).astype(float), rng.integers(-5, 6, (n, n)).astype(float)
        X = rng.integers(-5, 6, (n, 1)).astype(float)
        truth = (A @ B) @ X                                       # 整数，没有舍入，两种顺序逐位相同
        y = E.matrix_matrix_vector(A, B, X)
        assert y.shape == (n, 1) and np.array_equal(y, truth)
        inp = f"{n}\n" + " ".join(map(str, A.ravel())) + "\n" + " ".join(map(str, B.ravel())) + "\n" + " ".join(map(str, X.ravel())) + "\n"
        assert [float(t) for t in cpprun.run(exe, inp).split()] == list(truth.ravel())
