import numpy as np


def ols(X, y):
    return np.linalg.solve(X.T @ X, X.T @ y)


def ridge(X, y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def vif(X):
    return np.diag(np.linalg.inv(np.corrcoef(X, rowvar=False)))


def lasso_cd(X, y, lam, sweeps=500):
    n, p = X.shape
    b, r, c = np.zeros(p), y.copy(), (X**2).sum(0) / n
    for _ in range(sweeps):
        for j in range(p):
            z = X[:, j] @ r / n + c[j] * b[j]
            new = np.sign(z) * max(abs(z) - lam, 0) / c[j]
            r -= X[:, j] * (new - b[j])
            b[j] = new
    return b
