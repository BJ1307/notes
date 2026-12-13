"""R²、y 对 x 与 x 对 y、旋转坐标、主成分。只用来核对页面里的手算。"""
import numpy as np

X1 = np.array([0, 1, 2, 3], dtype=float)
Y1 = np.array([1, 3, 2, 5], dtype=float)


def r2(y, yhat):
    """R² = 1 − SSE/SST，SST 用 y 的均值。"""
    sse = float(((y - yhat) ** 2).sum())
    sst = float(((y - y.mean()) ** 2).sum())
    return 1 - sse / sst


def slopes(x, y):
    """y 对 x 的斜率、x 对 y 的斜率（画在 x–y 平面上的斜率是它的倒数）、相关系数。"""
    xc, yc = x - x.mean(), y - y.mean()
    sxy, sxx, syy = xc @ yc, xc @ xc, yc @ yc
    return sxy / sxx, sxy / syy, sxy / np.sqrt(sxx * syy)


def pca_slope(x, y):
    """第一主成分方向的斜率（总最小二乘 / 垂直距离最小）。"""
    c = np.cov(np.vstack([x, y]))
    w, v = np.linalg.eigh(c)
    d = v[:, np.argmax(w)]
    return d[1] / d[0]


def rotate(x, y, theta):
    c, s = np.cos(theta), np.sin(theta)
    return c * x - s * y, s * x + c * y


def line_angle_after_rotation(x, y, theta, method="ols"):
    """把坐标轴旋转 θ（等价于把数据旋转 −θ），在新坐标里拟合，再把直线转回原坐标：返回直线方向角（度，取 [0, 180)）。"""
    u, v = rotate(x, y, -theta)
    if method == "ols":
        b = slopes(u, v)[0]
    else:
        b = pca_slope(u, v)
    ang = np.arctan(b) + theta
    return np.degrees(ang) % 180


def r2_vs_regressors(n=50, kmax=40, reps=200, seed=0):
    """真模型 y = x + 噪声（真 R² = 0.5）；再加 k 个纯噪声自变量。返回样本内、样本外 R² 的平均。"""
    rng = np.random.default_rng(seed)
    ins = np.zeros(kmax + 1)
    outs = np.zeros(kmax + 1)
    for _ in range(reps):
        Z = rng.standard_normal((2 * n, kmax + 1))
        y = Z[:, 0] + rng.standard_normal(2 * n)
        for k in range(kmax + 1):
            A = np.column_stack([np.ones(2 * n), Z[:, : k + 1]])
            b = np.linalg.lstsq(A[:n], y[:n], rcond=None)[0]
            ins[k] += r2(y[:n], A[:n] @ b)
            yo = y[n:]
            outs[k] += 1 - ((yo - A[n:] @ b) ** 2).sum() / ((yo - y[:n].mean()) ** 2).sum()
    return ins / reps, outs / reps
