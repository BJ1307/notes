"""第 48 题：优化 A @ B @ X（A、B 是 n×n，X 是 n×1）。

Python 的 @ 从左往右结合：A @ B @ X 等于 (A @ B) @ X，先算一个 n×n 的矩阵乘积，O(n³)。
矩阵乘法满足结合律，改成 A @ (B @ X)：两次"矩阵乘向量"，O(n²)，中间结果只有 n 个数。
"""
import time

import numpy as np


def matrix_matrix_vector(A, B, X):
    """原题的写法：等价于 (A @ B) @ X。"""
    return A @ B @ X


def matrix_matrix_vector_fast(A, B, X):
    """优化后：先算 B @ X（n×1），再算 A @ (B @ X)（n×1）。输出形状和原来一样。"""
    return A @ (B @ X)


def mult_cost(p, q, r):
    """(p×q) 乘 (q×r) 需要的标量乘法次数：结果有 p·r 个元素，每个是长度 q 的点积。"""
    return p * q * r


def costs(n, k=1):
    """右边有 k 列时（X 是 n×k），两种顺序的乘法次数和中间结果的大小（元素个数）。"""
    left = mult_cost(n, n, n) + mult_cost(n, n, k)       # (A @ B) 再乘 X
    right = mult_cost(n, n, k) + mult_cost(n, n, k)      # B @ X 再被 A 乘
    return dict(left_mults=left, right_mults=right, left_temp=n * n, right_temp=n * k)


def matmul_loops(P, Q):
    """纯 Python 三重循环的矩阵乘法（只用于小 n 的演示和计数），返回 (结果, 乘法次数)。"""
    p, q, r = len(P), len(Q), len(Q[0])
    C = [[0.0] * r for _ in range(p)]
    count = 0
    for i in range(p):
        for t in range(q):
            a = P[i][t]
            for j in range(r):
                C[i][j] += a * Q[t][j]
                count += 1
    return C, count


def chain_order(dims):
    """矩阵连乘的最优加括号（动态规划）。第 i 个矩阵的形状是 dims[i] × dims[i+1]。

    m[i][j] = 把第 i..j 个矩阵乘起来的最少乘法次数；s[i][j] = 最后一次乘法的分割点。
    m[i][j] = min_{i≤s<j} m[i][s] + m[s+1][j] + dims[i]·dims[s+1]·dims[j+1]。
    返回 (最少次数, 括号表达式)。
    """
    k = len(dims) - 1
    m = [[0] * k for _ in range(k)]
    s = [[0] * k for _ in range(k)]
    for length in range(2, k + 1):                        # 先算短的链，再算长的
        for i in range(k - length + 1):
            j = i + length - 1
            m[i][j] = None
            for t in range(i, j):
                c = m[i][t] + m[t + 1][j] + dims[i] * dims[t + 1] * dims[j + 1]
                if m[i][j] is None or c < m[i][j]:
                    m[i][j], s[i][j] = c, t
    names = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    def expr(i, j):
        if i == j:
            return names[i]
        return f"({expr(i, s[i][j])} @ {expr(s[i][j] + 1, j)})"

    return m[0][k - 1], expr(0, k - 1)


def best_time(fn, *args, repeat=5):
    """运行 repeat 次取最短时间（秒），减少系统噪声的影响。"""
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(*args)
        best = min(best, time.perf_counter() - t0)
    return best


def make(n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, n)), rng.standard_normal((n, n)), rng.standard_normal((n, 1))


def compare(n, seed=0):
    """两种顺序的结果差多少（浮点数的结合律只是近似成立）。返回 (最大绝对差, 相对差, 结果的最大绝对值)。"""
    A, B, X = make(n, seed)
    y1 = matrix_matrix_vector(A, B, X)
    y2 = matrix_matrix_vector_fast(A, B, X)
    d = float(np.abs(y1 - y2).max())
    return d, d / float(np.abs(y1).max()), float(np.abs(y1).max())


if __name__ == "__main__":
    for n in (200, 800, 2000):
        A, B, X = make(n)
        t1, t2 = best_time(matrix_matrix_vector, A, B, X), best_time(matrix_matrix_vector_fast, A, B, X)
        print(n, f"{t1 * 1e3:.2f} ms", f"{t2 * 1e3:.3f} ms", compare(n))
    print(chain_order([4, 4, 4, 1]))
