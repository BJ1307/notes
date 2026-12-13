import numpy as np


def purged_walk_forward(n, h, n_folds=5, embargo=0, min_train=None):
    """时间顺序的前进式切分。样本 t 的标签用到 t+1 … t+h 的收益。
    验证块之前的训练样本，标签窗口不能伸进验证块：删掉最后 h 个（purge）。"""
    edges = np.linspace(0, n, n_folds + 2, dtype=int)
    min_train = edges[1] if min_train is None else min_train
    for k in range(1, n_folds + 1):
        lo, hi = edges[k], edges[k + 1]
        train = np.arange(0, max(lo - h - embargo, 0))
        if len(train) < min_train // 2:
            continue
        yield train, np.arange(lo, hi)


def ridge_path_scores(X, y, folds, lams):
    """每一折：只用训练部分标准化、只用训练部分拟合；对一串 λ 算验证集的均方误差。"""
    out = np.zeros(len(lams))
    for tr, te in folds:
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1
        Z, Zt = (X[tr] - mu) / sd, (X[te] - mu) / sd
        ym = y[tr].mean()
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        uy = U.T @ (y[tr] - ym)
        for i, lam in enumerate(lams):
            b = Vt.T @ (s / (s ** 2 + lam) * uy)
            out[i] += np.mean((y[te] - ym - Zt @ b) ** 2)
    return out / len(folds)
