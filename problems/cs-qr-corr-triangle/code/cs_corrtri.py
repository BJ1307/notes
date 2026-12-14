"""第 340 题（citsec onsite，QR 三面）：两道相关系数的基础题。

1. 知道 corr(x, y) = a、corr(y, w) = b，corr(x, w) 能取哪些值？
2. y 对 x 回归的斜率 a、x 对 y 回归的斜率 b，两者有什么关系？（a·b = r²）
"""
import numpy as np


def bounds(a, b):
    """corr(x, w) 的范围：a·b ± √((1 − a²)(1 − b²))。"""
    s = np.sqrt((1 - a * a) * (1 - b * b))
    return a * b - s, a * b + s


def det3(a, b, c):
    """相关矩阵 [[1, a, c], [a, 1, b], [c, b, 1]] 的行列式（x、y、w 的顺序；c = corr(x, w)）。"""
    return 1 - a * a - b * b - c * c + 2 * a * b * c


def feasible_scan(a, b, grid=200_001):
    """扫描 c，找出让 3×3 相关矩阵半正定的 c 的最小和最大值（数值核对公式）。"""
    c = np.linspace(-1, 1, grid)
    ok = []
    for ci in c[::200]:
        M = np.array([[1, a, ci], [a, 1, b], [ci, b, 1]])
        ok.append(np.linalg.eigvalsh(M).min() >= -1e-12)
    cc = c[::200][np.array(ok)]
    return cc.min(), cc.max()


def construct(a, b, rho_res, n=200_000, seed=0):
    """构造一组 x、y、w：x = a·y + √(1 − a²)·e1，w = b·y + √(1 − b²)·e2，corr(e1, e2) = rho_res。
    这时 corr(x, w) = a·b + √(1 − a²)√(1 − b²)·rho_res。"""
    rng = np.random.default_rng(seed)
    y = rng.standard_normal(n)
    z1 = rng.standard_normal(n); z2 = rng.standard_normal(n)
    e1 = z1; e2 = rho_res * z1 + np.sqrt(1 - rho_res**2) * z2
    x = a * y + np.sqrt(1 - a * a) * e1
    w = b * y + np.sqrt(1 - b * b) * e2
    return x, y, w


def slopes(x, y):
    """y 对 x 的斜率 cov/var(x)，x 对 y 的斜率 cov/var(y)，相关系数 r。"""
    c = np.cov(x, y)
    return c[0, 1] / c[0, 0], c[0, 1] / c[1, 1], c[0, 1] / np.sqrt(c[0, 0] * c[1, 1])
