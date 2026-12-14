import numpy as np
import pandas as pd


def design(df, extra=None):
    X = pd.get_dummies(df[["x1", "x2", "x3", "x4", "x5"]], drop_first=True, dtype=float)
    for name, col in (extra or {}).items():
        X[name] = col
    X.insert(0, "const", 1.0)
    return X


def ols(X, y):
    A, y = X.to_numpy(), np.asarray(y, float)
    XtX = A.T @ A
    beta = np.linalg.solve(XtX, A.T @ y)
    resid = y - A @ beta
    s2 = resid @ resid / (len(y) - A.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(XtX)))
    return pd.DataFrame({"beta": beta, "se": se, "t": beta / se}, index=X.columns), resid


def r2(y, pred):
    y = np.asarray(y, float)
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def binned(x, r, k=10):
    return pd.Series(np.asarray(r), index=x.index).groupby(pd.qcut(x, k), observed=True).mean()


def cv_r2(X, y, k=5, seed=0):
    A, y = X.to_numpy(), np.asarray(y, float)
    folds = np.array_split(np.random.default_rng(seed).permutation(len(y)), k)
    out = []
    for f in folds:
        tr = np.setdiff1d(np.arange(len(y)), f)
        b = np.linalg.solve(A[tr].T @ A[tr], A[tr].T @ y[tr])
        out.append(r2(y[f], A[f] @ b))
    return np.mean(out)
