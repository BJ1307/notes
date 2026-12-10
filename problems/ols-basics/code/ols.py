"""第 58 题：OLS 是什么、损失函数是什么。

本文件把 OLS 从头算一遍：
  fit_simple      一元回归的闭式解：斜率 = 协方差 / 方差，截距 = ȳ − 斜率·x̄
  fit_normal      多元：解正规方程 XᵀX β = Xᵀy
  fit_lstsq       多元：用 QR 分解（numpy.linalg.lstsq），数值上更稳
  sse             损失函数：残差平方和 ‖y − Xβ‖²
  gradient_descent  不用公式，沿着损失下降最快的方向一步步走到最低点
  lad_simple      最小绝对偏差（|残差| 之和最小），用来和平方损失对比异常值的影响
随机数用 splitmix64 + Box–Muller，和 C++ 版本逐位相同。
"""
import numpy as np

GOLDEN = np.uint64(0x9E3779B97F4A7C15)   # splitmix64 每次加的常数（黄金分割比 × 2^64）
C1 = np.uint64(0xBF58476D1CE4E5B9)       # splitmix64 的两个乘法常数
C2 = np.uint64(0x94D049BB133111EB)
TWO53 = 2.0 ** -53                        # 把 53 位整数变成 (0, 1] 上的小数用的比例

X4 = np.array([1.0, 2.0, 3.0, 4.0])       # 手算用的 4 个点
Y4 = np.array([1.0, 3.0, 2.0, 5.0])


def splitmix64(seed, n):
    """第 i 个随机数 = 把 seed + i·GOLDEN 搅拌三次。向量化，一次算 n 个。"""
    with np.errstate(over="ignore"):                       # uint64 乘法溢出是故意的（等于对 2^64 取模）
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        return z ^ (z >> np.uint64(31))


def normals(seed, n):
    """n 个标准正态数：每两个均匀数用 Box–Muller 变出一个。"""
    o = splitmix64(seed, 2 * n)
    u1 = ((o[0::2] >> np.uint64(11)).astype(np.float64) + 1.0) * TWO53   # (0, 1]，保证 log 有意义
    u2 = (o[1::2] >> np.uint64(11)).astype(np.float64) * TWO53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def make_data(n, beta, seed, noise=1.0):
    """X 第一列全是 1（截距），其余列是标准正态；y = Xβ + 噪声。返回 (X, y)。"""
    p = len(beta)
    z = normals(seed, n * p)                       # 一次抽够：前 n(p−1) 个当特征，最后 n 个当噪声
    X = np.ones((n, p))
    X[:, 1:] = z[: n * (p - 1)].reshape(n, p - 1)  # 按行填：第 i 行的特征是 z[i(p−1) : (i+1)(p−1)]
    y = X @ np.asarray(beta, dtype=float) + noise * z[n * (p - 1):]
    return X, y


def fit_simple(x, y):
    """一元回归 y ≈ a + b·x：b = Σ(x−x̄)(y−ȳ) / Σ(x−x̄)²，a = ȳ − b·x̄。"""
    dx, dy = x - x.mean(), y - y.mean()            # 先去均值
    b = (dx * dy).sum() / (dx * dx).sum()          # 协方差 / 方差（分母里的 n 约掉了）
    return y.mean() - b * x.mean(), b


def fit_normal(X, y):
    """解正规方程 XᵀX β = Xᵀy。用 solve 而不是先求逆再乘。"""
    return np.linalg.solve(X.T @ X, X.T @ y)


def fit_lstsq(X, y):
    """QR / SVD 解最小二乘：不形成 XᵀX，条件数不会被平方，数值更稳。"""
    return np.linalg.lstsq(X, y, rcond=None)[0]


def sse(beta, X, y):
    """损失函数：残差平方和 Σ(yᵢ − xᵢᵀβ)²。"""
    r = y - X @ beta
    return float(r @ r)


def gradient_descent(X, y, lr, steps, beta0=None):
    """梯度下降：∇L = −2Xᵀ(y − Xβ)。用 L/n 的梯度（学习率不随 n 变），返回每一步的 β。"""
    n, p = X.shape
    beta = np.zeros(p) if beta0 is None else np.array(beta0, dtype=float)
    path = [beta.copy()]
    for _ in range(steps):
        grad = -2.0 * X.T @ (y - X @ beta) / n     # 平均损失的梯度
        beta = beta - lr * grad                    # 往下坡方向走一小步
        path.append(beta.copy())
    return np.array(path)


def lad_simple(x, y, iters=200):
    """最小绝对偏差 Σ|yᵢ − a − b·xᵢ| 最小：用迭代重加权最小二乘（IRLS），权重 = 1/|残差|。"""
    X = np.column_stack([np.ones_like(x), x])
    beta = fit_normal(X, y)                        # 从 OLS 出发
    for _ in range(iters):
        w = 1.0 / np.maximum(np.abs(y - X @ beta), 1e-9)   # 残差大的点权重小
        Xw = X * w[:, None]
        beta = np.linalg.solve(X.T @ Xw, Xw.T @ y)        # 加权最小二乘：Σ wᵢ rᵢ² 最小
    return beta


def condition_demo(deg=10, n=60):
    """多项式回归（列是 1, x, x², …），无噪声数据。比较正规方程和 QR 解回真系数的误差。"""
    x = np.linspace(0.0, 1.0, n)
    X = np.vander(x, deg + 1, increasing=True)     # 列：x⁰, x¹, …, x^deg
    beta = np.ones(deg + 1)                         # 真系数全是 1
    y = X @ beta
    err_n = np.max(np.abs(fit_normal(X, y) - beta))
    err_q = np.max(np.abs(fit_lstsq(X, y) - beta))
    return np.linalg.cond(X), np.linalg.cond(X.T @ X), err_n, err_q


if __name__ == "__main__":
    a, b = fit_simple(X4, Y4)
    print("4 个点：a =", round(a, 10), "b =", round(b, 10))
    X, y = make_data(200, [1.0, 2.0, -0.5], 7)
    print("正规方程:", fit_normal(X, y).round(6), " QR:", fit_lstsq(X, y).round(6))
    print("梯度下降 500 步:", gradient_descent(X, y, 0.1, 500)[-1].round(6))
    print("条件数演示:", condition_demo())
