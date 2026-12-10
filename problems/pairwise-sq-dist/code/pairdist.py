"""第 51 题：所有有序样本对的平方距离之和 Σ_i Σ_j ‖x_i − x_j‖²（X 是 N×d，每行一个样本，已经大致去均值）。

恒等式：Σ_i Σ_j ‖x_i − x_j‖² = 2N·Σ_i ‖x_i‖² − 2‖Σ_i x_i‖² = 2N·Σ_i ‖x_i − x̄‖²。
原写法 O(N²d) 时间、O(Nd) 额外空间（每一轮都生成 N×d 的临时数组）；改后 O(Nd) 时间、O(d) 额外空间。
"""
import math
import time

import numpy as np


def sum_pairwise_squared_distances(X):
    """原题的写法（照抄）。"""
    return float(
        sum(np.sum([(X - x) ** 2]) for x in X)
    )


def fast_assume_zero_mean(X):
    """只用 2N·Σ‖x_i‖²：假设均值恰好为 0。均值只是"大致"为 0 时，差一项 2‖Σx_i‖²。"""
    N = X.shape[0]
    return float(2 * N * np.einsum("ij,ij->", X, X))      # einsum 直接求 Σ x_ij²，不生成 X**2 这个临时数组


def fast_identity(X):
    """完整的恒等式 2N·Σ‖x_i‖² − 2‖Σx_i‖²：不需要去均值的假设，但数据均值很大时两项相减会丢精度。"""
    N = X.shape[0]
    s = X.sum(axis=0)                                     # 长度 d 的列和
    return float(2 * N * np.einsum("ij,ij->", X, X) - 2 * s @ s)


def fast_centered(X, block=4096):
    """推荐：先求均值（O(d) 空间），再按块累加 Σ‖x_i − x̄‖²，乘 2N。

    分块是为了不生成整个 N×d 的 X − x̄：每次只处理 block 行，临时数组 O(block·d)。
    平移不改变两两距离，所以先减均值完全不影响答案，还能避免大数相减。
    """
    N = X.shape[0]
    if N == 0:
        return 0.0
    mu = X.mean(axis=0)
    total = 0.0
    for s in range(0, N, block):
        D = X[s:s + block] - mu
        total += float(np.einsum("ij,ij->", D, D))
    return 2.0 * N * total


def brute_matrix(X):
    """要避免的写法：先算 N×N 的平方距离矩阵（只用于小 N 的核对）。"""
    D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
    return float(D.sum())


def exact_fsum(X):
    """高精度对照：按定义两两相减（O(N²d)），用 math.fsum 精确求和。只用于小 N。"""
    terms = []
    for i in range(len(X)):
        d = X - X[i]
        terms.extend((d * d).ravel().tolist())
    return math.fsum(terms)


def make(N, d, seed=0, offset=0.0, demean=True):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, d))
    if demean:
        X -= X.mean(axis=0)                               # 题目说已经去过均值（浮点下只是"大致"为 0）
    return X + offset


def best_time(fn, *args, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(*args)
        best = min(best, time.perf_counter() - t0)
    return best


if __name__ == "__main__":
    X = np.array([[1.0, 2.0], [-1.0, 0.0], [0.0, -2.0]])
    print(sum_pairwise_squared_distances(X), brute_matrix(X), fast_assume_zero_mean(X), fast_identity(X), fast_centered(X))
    X = make(300, 5)
    print(sum_pairwise_squared_distances(X), fast_centered(X), exact_fsum(X))
    Y = make(300, 5, offset=1e6)
    print(exact_fsum(Y), sum_pairwise_squared_distances(Y), fast_identity(Y), fast_centered(Y), fast_assume_zero_mean(Y))
