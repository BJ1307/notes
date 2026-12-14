"""第 362 题：岭回归的残差、闭式解、用途；某个特征放大 2 倍；复制一个特征；惩罚改成 ||β − β0||²。
全部在中心化后的数据上做（不放截距、截距不罚）。"""
import numpy as np
from scipy.optimize import minimize


def ridge(X, y, lam, beta0=None, pen=None):
    """最小化 ||y − Xβ||² + Σ_j pen_j (β_j − β0_j)²；pen 缺省为 λ。"""
    p = X.shape[1]
    b0 = np.zeros(p) if beta0 is None else np.asarray(beta0, float)
    D = np.diag(np.full(p, lam) if pen is None else np.asarray(pen, float))
    return np.linalg.solve(X.T @ X + D, X.T @ y + D @ b0)


def objective(b, X, y, lam, beta0=None):
    b0 = np.zeros(X.shape[1]) if beta0 is None else beta0
    r = y - X @ b
    return r @ r + lam * np.sum((b - b0) ** 2)


def numeric_min(X, y, lam, beta0=None):
    p = X.shape[1]
    r = minimize(objective, np.zeros(p), args=(X, y, lam, beta0), method="BFGS", options={"gtol": 1e-10})
    return r.x


def data(n=100, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    X = np.column_stack([z + 0.6 * rng.normal(size=n), z + 0.6 * rng.normal(size=n), rng.normal(size=n)])
    y = X @ np.array([1.0, -0.5, 0.8]) + rng.normal(size=n)
    X -= X.mean(0); y = y - y.mean()
    return X, y


def toy():
    """手算用：一个特征 x = (−1, 0, 1)，y = (−2, 0, 2)，所以 Sxx = 2、Sxy = 4。"""
    return np.array([[-1.0], [0.0], [1.0]]), np.array([-2.0, 0.0, 2.0])


def scaled_check(X, y, lam, j=0, c=2.0):
    """把第 j 个特征乘 c。返回 (原系数, 放大后该特征的系数, 原系数除以 c, 用“该坐标惩罚 λ/c²”算出的原单位系数除以 c)。"""
    b = ridge(X, y, lam)
    Xs = X.copy(); Xs[:, j] *= c
    bs = ridge(Xs, y, lam)
    pen = np.full(X.shape[1], lam); pen[j] = lam / c ** 2
    bt = ridge(X, y, lam, pen=pen)
    return b[j], bs[j], b[j] / c, bt[j] / c, bs, bt


def duplicate_check(X, y, lam, j=0, copies=2):
    """第 j 个特征出现 copies 次（原来的加上复制的）。返回各份的系数、它们的和、用“该坐标惩罚 λ/copies”算出的系数。"""
    Xd = np.column_stack([X] + [X[:, [j]]] * (copies - 1))
    bd = ridge(Xd, y, lam)
    parts = [bd[j]] + list(bd[X.shape[1]:])
    pen = np.full(X.shape[1], lam); pen[j] = lam / copies
    bt = ridge(X, y, lam, pen=pen)
    return np.array(parts), float(np.sum(parts)), bt[j], bd, bt


def beta0_check(X, y, lam, beta0):
    """惩罚 ||β − β0||² 的闭式解，三种算法：直接解、换元成普通岭回归、数值最小化。"""
    direct = ridge(X, y, lam, beta0=beta0)
    shift = beta0 + ridge(X, y - X @ beta0, lam)
    num = numeric_min(X, y, lam, beta0)
    return direct, shift, num


def one_feature_curves(lams, Sxx=2.0, Sxy=4.0):
    """一个特征时三种情形在原单位下的系数：原样、放大 2 倍（乘回 2）、复制成两份（两份之和）。"""
    orig = Sxy / (Sxx + lams)
    scaled = 2 * (2 * Sxy / (4 * Sxx + lams))
    dup = 2 * (Sxy / (2 * Sxx + lams))
    return orig, scaled, dup


def collinear_sd(lam=10.0, reps=300, n=60, seed=5):
    """两个高度相关的特征，重复抽样：OLS 与岭回归系数的标准差。"""
    rng = np.random.default_rng(seed)
    ols, rid = [], []
    for _ in range(reps):
        z = rng.normal(size=n)
        X = np.column_stack([z + 0.1 * rng.normal(size=n), z + 0.1 * rng.normal(size=n)])
        y = X @ np.array([1.0, 1.0]) + rng.normal(size=n)
        ols.append(np.linalg.lstsq(X, y, rcond=None)[0]); rid.append(ridge(X, y, lam))
    return np.std(ols, axis=0), np.std(rid, axis=0), np.mean(rid, axis=0)
