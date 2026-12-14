import numpy as np


def sum_matrix_product(A, B):
    return float(A.sum(axis=0) @ B.sum(axis=1))


if __name__ == "__main__":
    import sys
    data = sys.stdin.read().split()
    n = int(data[0])
    v = np.array(data[1:1 + 2 * n * n], dtype=float)
    A, B = v[:n * n].reshape(n, n), v[n * n:].reshape(n, n)
    s = sum_matrix_product(A, B)
    print(type(s).__name__, s)
