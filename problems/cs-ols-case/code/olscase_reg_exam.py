import numpy as np


def ridge(A, y, lam):
    D = np.eye(A.shape[1]); D[0, 0] = 0.0
    return np.linalg.solve(A.T @ A + lam * D, A.T @ y)


def lasso(A, y, lam, sweeps=200):
    n, k = A.shape
    beta, r = np.zeros(k), y.astype(float).copy()
    c = (A ** 2).sum(0) / n
    for _ in range(sweeps):
        for j in range(k):
            r += A[:, j] * beta[j]
            z = A[:, j] @ r / n
            beta[j] = z / c[j] if j == 0 else np.sign(z) * max(abs(z) - lam, 0.0) / c[j]
            r -= A[:, j] * beta[j]
    return beta
