import numpy as np


def sum_pairwise_squared_distances(X, block=4096):
    X = np.asarray(X, dtype=float)
    N = X.shape[0]
    if N == 0:
        return 0.0
    mu = X.mean(axis=0)                             # 实际的均值，不假设它是 0
    s = 0.0
    for start in range(0, N, block):                # 分块：临时数组最多 block×d
        D = X[start:start + block] - mu
        s += np.einsum("ij,ij->", D, D)             # 平方和，不再生成 D**2
    return float(2 * N * s)


if __name__ == "__main__":
    import sys
    data = sys.stdin.read().split()
    N, d = int(data[0]), int(data[1])
    X = np.array(data[2:2 + N * d], dtype=float).reshape(N, d)
    print(sum_pairwise_squared_distances(X))
