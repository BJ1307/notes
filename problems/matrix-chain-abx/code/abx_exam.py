import numpy as np


def matrix_matrix_vector(A, B, X):
    return A @ (B @ X)


if __name__ == "__main__":
    import sys
    data = sys.stdin.read().split()
    n = int(data[0])
    v = np.array(data[1:1 + 2 * n * n + n], dtype=float)
    A = v[:n * n].reshape(n, n)
    B = v[n * n:2 * n * n].reshape(n, n)
    X = v[2 * n * n:].reshape(n, 1)
    y = matrix_matrix_vector(A, B, X)
    print(y.shape, " ".join(f"{t:.10g}" for t in y.ravel()))
