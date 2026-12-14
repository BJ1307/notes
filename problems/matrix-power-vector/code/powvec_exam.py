import numpy as np


def matrix_power_vector(A, x, k):
    if k < 0:
        raise ValueError("k must be nonnegative")
    y = np.array(x, dtype=float)                # k = 0：x 的浮点副本，等于 I @ x
    P = np.array(A, dtype=float)                # P 依次是 A, A^2, A^4, ...
    n = P.shape[0]
    if k <= n * k.bit_length():                 # k 小：直接 k 次 y = A @ y
        for _ in range(k):
            y = P @ y
        return y
    while k:
        if k & 1:
            y = P @ y                           # 这一位是 1：乘到向量上
        k >>= 1
        if k:
            P = P @ P                           # 还有更高的位才平方
    return y


if __name__ == "__main__":
    import sys
    data = sys.stdin.read().split()
    n, k = int(data[0]), int(data[1])
    v = np.array(data[2:2 + n * n + n], dtype=float)
    y = matrix_power_vector(v[:n * n].reshape(n, n), v[n * n:].reshape(n, 1), k)
    print(y.shape, " ".join(f"{t:.12g}" for t in y.ravel()))
