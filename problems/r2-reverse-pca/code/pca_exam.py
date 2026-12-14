import numpy as np


def pca(X, k, standardize=False):
    mu = X.mean(axis=0)
    Xc = X - mu
    sd = Xc.std(axis=0, ddof=1) if standardize else np.ones(X.shape[1])
    Z = Xc / sd
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    var = s ** 2 / (len(X) - 1)
    comps = Vt[:k]
    scores = Z @ comps.T
    return comps, var[:k], var[:k] / var.sum(), scores, mu, sd


def transform(Xnew, comps, mu, sd):
    return ((Xnew - mu) / sd) @ comps.T


def power_iteration(C, iters=500, seed=0):
    v = np.random.default_rng(seed).normal(size=C.shape[0])
    for _ in range(iters):
        v = C @ v
        v /= np.linalg.norm(v)
    return v, v @ C @ v
