"""第 50 题：优化 A @ B 所有元素之和（A、B 是稠密的 n×n 矩阵）。

所有元素之和 = 1ᵀ (A B) 1 = (1ᵀ A)(B 1) = Σ_k (A 第 k 列的和)·(B 第 k 行的和)。
原写法：O(n³) 时间、O(n²) 额外空间（临时矩阵 A @ B）。
改后：O(n²) 时间、O(n) 额外空间（两个长度 n 的向量）；按列遍历 A 时可以做到 O(1) 额外空间。
"""
import math
import time

import numpy as np


def sum_matrix_product(A, B):
    """原题的写法。"""
    return float(np.sum(A @ B))


def sum_fast(A, B):
    """A 的列和（长度 n）点乘 B 的行和（长度 n）。"""
    return float(A.sum(axis=0) @ B.sum(axis=1))


def sum_loops_o1(A, B):
    """纯 Python 循环版本：对每个 k，现算 A 第 k 列的和与 B 第 k 行的和，只用几个标量。O(n²) 时间、O(1) 额外空间。"""
    n = len(A)
    total = 0.0
    for k in range(n):
        col = 0.0
        for i in range(n):
            col += A[i][k]                 # A 的第 k 列（按列走，内存不连续）
        row = 0.0
        for j in range(n):
            row += B[k][j]                 # B 的第 k 行（按行走，内存连续）
        total += col * row
    return total


def sum_fsum(A, B):
    """更准的版本：列和、行和以及最后的点积都用 math.fsum（逐项精确求和，只在最后舍入一次）。"""
    col = [math.fsum(A[:, k]) for k in range(A.shape[1])]
    row = [math.fsum(B[k, :]) for k in range(B.shape[0])]
    return math.fsum(c * r for c, r in zip(col, row))


def make(n, seed=0, offset=0.0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, n)) + offset, rng.standard_normal((n, n)) + offset


def best_time(fn, *args, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(*args)
        best = min(best, time.perf_counter() - t0)
    return best


if __name__ == "__main__":
    A = np.array([[1.0, 2], [3, 4]]); B = np.array([[5.0, 6], [7, 8]])
    print(A @ B, sum_matrix_product(A, B), sum_fast(A, B), sum_loops_o1(A.tolist(), B.tolist()))
    for n in (500, 2000):
        A, B = make(n)
        print(n, best_time(sum_matrix_product, A, B), best_time(sum_fast, A, B),
              sum_matrix_product(A, B), sum_fast(A, B), sum_fsum(A, B))
