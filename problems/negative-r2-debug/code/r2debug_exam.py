import numpy as np


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def diagnose(Xtr, ytr, Xte, yte, lams=(0, 1, 10, 100, 1000)):
    rep = {"nan": [int(np.isnan(a).sum()) for a in (Xtr, ytr, Xte, yte)]}
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    rep["x_shift"] = np.abs(Xte.mean(0) - mu) / sd
    rep["x_scale"] = Xte.std(0) / sd
    rep["y_shift"] = (yte.mean() - ytr.mean()) / ytr.std()
    rep["r2_const"] = r2(yte, np.full(len(yte), ytr.mean()))
    Z, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    s = np.linalg.svd(Z, compute_uv=False)
    rep["sv"], rep["cond"] = s, s[0] / s[-1]
    n = Z.shape[1]
    for lam in lams:
        A = np.vstack([Z, np.sqrt(lam) * np.eye(n)])
        b = np.linalg.lstsq(A, np.r_[ytr - ytr.mean(), np.zeros(n)], rcond=None)[0]
        p = ytr.mean() + Zte @ b
        e = yte - p
        rep[lam] = dict(norm=np.linalg.norm(b), r2_train=r2(ytr, ytr.mean() + Z @ b), r2_test=r2(yte, p),
                        bias2=e.mean() ** 2 / yte.var(), corr=np.corrcoef(p, yte)[0, 1], k=p.std() / yte.std())
    return rep
