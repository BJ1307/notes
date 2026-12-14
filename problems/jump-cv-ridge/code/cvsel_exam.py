import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def fold_scores(X, y, k=5, seed=0):
    S = np.empty((k, X.shape[1]))
    for i, (tr, te) in enumerate(KFold(k, shuffle=True, random_state=seed).split(X)):
        for j in range(X.shape[1]):
            m = LinearRegression().fit(X[tr][:, [j]], y[tr])
            S[i, j] = r2(y[te], m.predict(X[te][:, [j]]))
    return S


def pick(X, y, n_perm=50, seed=0):
    S = fold_scores(X, y)
    mean, se = S.mean(0), S.std(0, ddof=1) / np.sqrt(len(S))
    j = int(mean.argmax())
    rng = np.random.default_rng(seed)
    null = np.array([fold_scores(X, rng.permutation(y)).mean(0).max() for _ in range(n_perm)])
    pval = (1 + np.sum(null >= mean[j])) / (1 + n_perm)
    return j, mean[j], se[j], int((S[:, j] > 0).sum()), pval


def nested(X, y, k=5):
    out = []
    for tr, te in KFold(k, shuffle=True, random_state=1).split(X):
        j = int(fold_scores(X[tr], y[tr]).mean(0).argmax())
        m = LinearRegression().fit(X[tr][:, [j]], y[tr])
        out.append(r2(y[te], m.predict(X[te][:, [j]])))
    return np.mean(out)
