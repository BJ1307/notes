"""第 37 题：带截距的 OLS 加入一个新自变量，旧拟合值 ŷ_old 和拟合值的变化 Δŷ = ŷ_new − ŷ_old 的样本内相关系数。

核心事实（几何）：ŷ_old 是 y 在 span(1, X) 上的投影；新增的自变量 z 先去掉它在 span(1, X) 上的部分，
剩下 z̃ = z − P z（和旧空间垂直）。新拟合多出来的部分就是 y 在 z̃ 上的投影：Δŷ = γ z̃，γ = z̃ᵀy / z̃ᵀz̃。
所以 Δŷ 和 ŷ_old 垂直、Δŷ 的均值为 0，样本相关系数为 0（有定义时）。
"""
import numpy as np


def design(X, intercept=True):
    X = np.asarray(X, float)
    X = X.reshape(len(X), -1)
    return np.column_stack([np.ones(len(X)), X]) if intercept else X


def fitted(X, y, intercept=True):
    """OLS 拟合值（用 lstsq，自变量共线时也能给出唯一的拟合值）。"""
    A = design(X, intercept)
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    return A @ coef, coef


def corr(a, b, tol=1e-12):
    """样本相关系数；某一个方差（几乎）为 0 时没有定义，返回 None。"""
    a = a - a.mean(); b = b - b.mean()
    na, nb = np.sqrt(a @ a), np.sqrt(b @ b)
    scale = max(1.0, np.abs(a).max(initial=0), np.abs(b).max(initial=0))
    if na < tol * scale * np.sqrt(len(a)) or nb < tol * scale * np.sqrt(len(b)):
        return None
    return float(a @ b / (na * nb))


def add_predictor(X, z, y, intercept=True):
    """返回 dict：旧拟合、新拟合、变化、相关系数，以及 z̃、γ 等中间量。"""
    X = np.asarray(X, float).reshape(len(y), -1)
    y_old, c_old = fitted(X, y, intercept)
    Xn = np.column_stack([X, z])
    y_new, c_new = fitted(Xn, y, intercept)
    d = y_new - y_old
    A = design(X, intercept)
    z_t = z - A @ np.linalg.lstsq(A, z, rcond=None)[0]        # z 去掉旧空间里的部分
    gamma = float(z_t @ y / (z_t @ z_t)) if z_t @ z_t > 1e-20 * max(1.0, z @ z) else 0.0
    return dict(y_old=y_old, y_new=y_new, delta=d, corr=corr(y_old, d), coef_old=c_old, coef_new=c_new,
                z_tilde=z_t, gamma=gamma)


def r2(y, yhat):
    yc = y - y.mean()
    return 1 - np.sum((y - yhat) ** 2) / (yc @ yc)


def make_data(n=40, seed=0, k=2):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, k))
    z = 0.6 * X[:, 0] - 0.3 * X[:, 1] + 0.8 * rng.standard_normal(n)      # 和旧自变量相关
    y = 1.0 + X @ np.array([1.0, -0.5])[:k] + 0.7 * z + rng.standard_normal(n)
    return X, z, y


def out_of_sample_corrs(n_train=40, n_test=40, reps=2000, seed=0):
    """在训练集上拟合两个模型，在测试集上算 corr(ŷ_old, ŷ_new − ŷ_old)。返回每次的相关系数。"""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        X = rng.standard_normal((n_train + n_test, 2))
        z = 0.6 * X[:, 0] + 0.8 * rng.standard_normal(n_train + n_test)
        y = X @ np.array([1.0, -0.5]) + 0.3 * z + rng.standard_normal(n_train + n_test)
        tr, te = slice(0, n_train), slice(n_train, None)
        A_old, A_new = design(X), design(np.column_stack([X, z]))
        b_old = np.linalg.lstsq(A_old[tr], y[tr], rcond=None)[0]
        b_new = np.linalg.lstsq(A_new[tr], y[tr], rcond=None)[0]
        yo, yn = A_old[te] @ b_old, A_new[te] @ b_new
        out.append(corr(yo, yn - yo))
    return np.array(out)


def no_intercept_example(seed=27, n=30):
    """不带截距时的反例：自变量不是以 0 为中心，Δŷ 的均值不为 0，相关系数明显不是 0。"""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 1)) + 2
    z = rng.standard_normal(n) + rng.uniform(-3, 3)
    y = 1 + 0.5 * X[:, 0] + 0.8 * z + rng.standard_normal(n)
    return X, z, y
