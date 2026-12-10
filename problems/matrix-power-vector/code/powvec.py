"""第 49 题：优化 A^k @ x（A 是 n×n、没有特殊结构，x 是 n×1，k 很大）。

原写法：从单位阵开始乘 k 次 A，每次是 n×n 乘 n×n，O(k·n³) 时间、O(n²) 额外空间。
三种改法：
  matvec    从 x 开始，每次 y = A @ y，k 次矩阵乘向量：O(k·n²) 时间、O(n) 额外空间
  squaring  二进制拆 k：只对矩阵做平方，凡是 k 这一位为 1，就把当前的 A^(2^i) 乘到向量上：
            ⌊log₂k⌋ 次平方 + popcount(k) 次矩阵乘向量，O(n³ log k) 时间、O(n²) 额外空间
  auto      按代价估计在两者之间选：k·n² 和 n³·log₂k 谁小用谁
"""
import time

import numpy as np


def matrix_power_vector(A, x, k):
    """原题的写法（照抄）。"""
    y = np.eye(A.shape[0], dtype=float)
    for _ in range(k):
        y = y @ A
    return y @ x


def _check(A, x, k):
    if k < 0:
        raise ValueError("k 必须是非负整数")
    n = A.shape[0]
    if A.shape != (n, n) or x.shape[0] != n:
        raise ValueError("形状不匹配")


def power_matvec(A, x, k):
    """k 次矩阵乘向量。k = 0 时直接返回 x 的浮点副本（和原写法 I @ x 一样）。"""
    _check(A, x, k)
    y = np.array(x, dtype=float)           # 拷贝一份，转成浮点，不改调用者的 x
    for _ in range(k):
        y = A @ y                          # 每次 n² 次乘法，只多用一个长度 n 的临时向量
    return y


def power_squaring(A, x, k, count=None):
    """二进制拆分。A^k = Π_{第 i 位为 1} A^(2^i)，这些矩阵都是 A 的幂，彼此可交换，乘到向量上的顺序无所谓。

    count 是字典时，记下做了几次"矩阵乘矩阵"和几次"矩阵乘向量"。
    """
    _check(A, x, k)
    y = np.array(x, dtype=float)
    P = np.array(A, dtype=float)           # P = A^(2^i)，从 i = 0 开始
    mm = mv = 0
    while k > 0:
        if k & 1:                          # 这一位是 1：把 A^(2^i) 乘到向量上
            y = P @ y
            mv += 1
        k >>= 1
        if k > 0:                          # 还有更高的位，才需要下一次平方
            P = P @ P
            mm += 1
    if count is not None:
        count.update(mm=mm, mv=mv)
    return y


def cost_matvec(n, k):
    """矩阵乘向量的循环：k 次，每次 n² 次乘法。"""
    return k * n * n


def cost_squaring(n, k):
    """二进制拆分：⌊log₂k⌋ 次平方（每次 n³），popcount(k) 次矩阵乘向量（每次 n²）。"""
    if k == 0:
        return 0
    return (k.bit_length() - 1) * n ** 3 + bin(k).count("1") * n * n


def cost_original(n, k):
    """原写法：k 次 n×n 乘 n×n，最后一次乘向量。"""
    return k * n ** 3 + n * n


def power_auto(A, x, k):
    """按乘法次数挑方法。转折点大约在 k ≈ n·log₂k。"""
    n = A.shape[0]
    if cost_matvec(n, k) <= cost_squaring(n, k):
        return power_matvec(A, x, k)
    return power_squaring(A, x, k)


def power_numpy(A, x, k):
    """numpy 自带的 matrix_power 也是二进制拆分，但它先算出整个 A^k，再乘 x。"""
    return np.linalg.matrix_power(np.asarray(A, dtype=float), k) @ np.asarray(x, dtype=float)


def power_eig(A, x, k):
    """特征分解：A = V Λ V⁻¹，A^k x = V Λ^k V⁻¹ x。一次 O(n³) 分解后和 k 几乎无关。

    但 A 没有特殊结构时，V 可能接近奇异（A 接近不可对角化），误差会被 V 的条件数放大，结果可以完全错。
    """
    _check(A, x, k)
    w, V = np.linalg.eig(np.asarray(A, dtype=float))
    c = np.linalg.solve(V, np.asarray(x, dtype=float))   # 解 V c = x，比求逆更稳
    y = V @ (w[:, None] ** k * c)
    return y.real                                         # 实矩阵的结果应是实数，虚部只剩舍入误差


def nearly_defective(n, eps=1e-9):
    """接近若尔当块的矩阵：对角线是 1 附近的数（相差 eps 量级），上对角线是 1。特征向量几乎平行。"""
    A = np.eye(n) + np.diag(np.ones(n - 1), 1)
    A += np.diag(eps * np.arange(n))
    return A / 1.0


def test_matrix(n, seed=0):
    """随机 n×n 矩阵，再除以谱半径（绝对值最大的特征值），让 A^k x 不会爆炸也不会衰减到 0。"""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    A /= np.abs(np.linalg.eigvals(A)).max()
    x = rng.standard_normal((n, 1))
    return A, x


def best_time(fn, *args, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(*args)
        best = min(best, time.perf_counter() - t0)
    return best


if __name__ == "__main__":
    A, x = test_matrix(100)
    for k in (0, 1, 2, 7, 100, 1000):
        r = [power_matvec(A, x, k), power_squaring(A, x, k), power_numpy(A, x, k)]
        print(k, [float(np.abs(v - r[0]).max()) for v in r], r[0].shape)
    c = {}
    power_squaring(A, x, 1000, c)
    print(c, cost_matvec(100, 1000), cost_squaring(100, 1000))
