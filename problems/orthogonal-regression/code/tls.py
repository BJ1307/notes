"""第 77 题：OLS 的理论依据；什么时候把"竖直距离"换成"垂直距离"（正交回归 / 总体最小二乘 / Deming 回归）。

  ols_slope(x, y)      竖直距离平方和最小：b = s_xy / s_xx
  reverse_slope(x, y)  反过来把 x 对 y 回归，再换算成 y 对 x 的斜率：s_yy / s_xy
  tls(x, y)            垂直距离平方和最小：协方差矩阵最大特征值的特征向量方向（= 第一主成分）
  deming(x, y, delta)  x、y 都有测量误差，误差方差之比 delta = var(y 的误差) / var(x 的误差) 已知时的最大似然
                       b = [s_yy − δ s_xx + √((s_yy − δ s_xx)² + 4 δ s_xy²)] / (2 s_xy)；δ = 1 就是 tls
  iv_two_measurements  同一个 x* 测两次：用第二次测量当工具变量，斜率不再被压缩
  tls_multi(X, y)      多元的总体最小二乘：对中心化的 [X, y] 做奇异值分解，取最小奇异值的右奇异向量
随机数用 splitmix64 + Box–Muller，固定种子，结果可以复现。
"""
import numpy as np

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)


def normals(seed, n):
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, 2 * n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        z = z ^ (z >> np.uint64(31))
    u1 = ((z[0::2] >> np.uint64(11)).astype(np.float64) + 1.0) * 2.0 ** -53
    u2 = (z[1::2] >> np.uint64(11)).astype(np.float64) * 2.0 ** -53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def moments(x, y):
    """样本的二阶中心矩（除以 n）：s_xx、s_yy、s_xy。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    dx, dy = x - x.mean(), y - y.mean()
    return dx @ dx / len(x), dy @ dy / len(x), dx @ dy / len(x)


def ols_slope(x, y):
    sxx, _, sxy = moments(x, y)
    return sxy / sxx


def reverse_slope(x, y):
    _, syy, sxy = moments(x, y)
    return syy / sxy


def deming(x, y, delta=1.0):
    sxx, syy, sxy = moments(x, y)
    d = syy - delta * sxx
    return (d + np.sqrt(d * d + 4 * delta * sxy * sxy)) / (2 * sxy)


def tls(x, y):
    """垂直距离：中心化后的协方差矩阵，最大特征值的特征向量 (v1, v2)，斜率 v2 / v1。"""
    sxx, syy, sxy = moments(x, y)
    w, v = np.linalg.eigh(np.array([[sxx, sxy], [sxy, syy]]))
    d = v[:, np.argmax(w)]
    return d[1] / d[0]


def intercept(x, y, b):
    """三种直线都经过样本的中心 (x̄, ȳ)。"""
    return float(np.mean(y) - b * np.mean(x))


def perp_ss(x, y, b):
    """斜率为 b、过中心的直线，所有点到它的垂直距离平方和：竖直残差² / (1 + b²)。"""
    r = (y - np.mean(y)) - b * (x - np.mean(x))
    return float(r @ r / (1 + b * b))


def errors_in_variables(n, slope, sd_x_err, sd_y_err, seed):
    """真实的 x* ~ N(0, 1)，y* = slope · x*；观测到的 x = x* + 误差，y = y* + 误差。"""
    z = normals(seed, 3 * n)
    xs = z[:n]
    return xs + sd_x_err * z[n:2 * n], slope * xs + sd_y_err * z[2 * n:], xs


def slope_vs_noise(noise_levels, n=20000, slope=2.0, sd_y_err=0.5, seed=1):
    """x 的测量误差越来越大时，各种估计的斜率。"""
    out = []
    for s in noise_levels:
        x, y, _ = errors_in_variables(n, slope, s, sd_y_err, seed)
        delta = (sd_y_err / s) ** 2 if s > 0 else np.inf
        out.append((s, ols_slope(x, y), reverse_slope(x, y), tls(x, y), deming(x, y, delta) if s > 0 else ols_slope(x, y)))
    return out


def prediction_mse(n=20000, slope=2.0, sd_x=0.7, sd_y=0.5, seed=3):
    """用带噪声的 x 预测 y：在新样本上 OLS 的均方误差最小（它就是为这个设计的），正确的 Deming 斜率反而更差。"""
    x, y, _ = errors_in_variables(n, slope, sd_x, sd_y, seed)
    xt, yt, _ = errors_in_variables(n, slope, sd_x, sd_y, seed + 100)
    res = {}
    for name, b in [("OLS", ols_slope(x, y)), ("Deming", deming(x, y, (sd_y / sd_x) ** 2)), ("TLS", tls(x, y))]:
        a = intercept(x, y, b)
        res[name] = (b, float(np.mean((yt - a - b * xt) ** 2)))
    return res


def hedge_example(n=5000, beta=1.5, sd_a=0.8, sd_b=1.2, seed=5):
    """两只股票的日收益：共同因子 f ~ N(0,1)；A = f + 特有部分（标准差 sd_a），B = beta · f + 特有部分（sd_b）。"""
    z = normals(seed, 3 * n)
    f = z[:n]
    return f + sd_a * z[n:2 * n], beta * f + sd_b * z[2 * n:]


def hedged_var(a, b, h):
    """持有 1 份 A、卖出 h 份 B 之后组合收益的方差。"""
    r = a - h * b
    return float(np.var(r))



def iv_two_measurements(n=20000, slope=2.0, sd_err=0.7, sd_y=0.5, seed=7):
    """x* ~ N(0,1) 测了两次：x1 = x* + u1，x2 = x* + u2（误差独立、同方差）；y = slope·x* + v。
    返回 (OLS 斜率, 工具变量斜率, 信度的估计, 误差方差的估计)。"""
    z = normals(seed, 4 * n)
    xs = z[:n]
    x1, x2 = xs + sd_err * z[n:2 * n], xs + sd_err * z[2 * n:3 * n]
    y = slope * xs + sd_y * z[3 * n:]
    c = np.cov(np.vstack([x1, x2, y]))
    return float(c[0, 2] / c[0, 0]), float(c[1, 2] / c[1, 0]), float(c[0, 1] / c[0, 0]), float(np.var(x1 - x2, ddof=1) / 2)


def tls_multi(X, y):
    """多元 TLS：中心化后对 [X, y] 做奇异值分解，最小奇异值的右奇异向量 v 是超平面的法向量，系数 = -v[:p] / v[p]。"""
    Z = np.column_stack([X, y])
    Z = Z - Z.mean(0)
    v = np.linalg.svd(Z, full_matrices=False)[2][-1]
    return -v[:-1] / v[-1]


def multi_example(n=20000, beta=(1.0, -0.5, 2.0), sd=0.5, seed=9):
    """三个真实的自变量 X* ~ N(0, I)，观测到的 X 和 y 都加了标准差 sd 的独立噪声。返回 (OLS 系数, TLS 系数)。"""
    beta = np.asarray(beta)
    p = len(beta)
    z = normals(seed, (2 * p + 1) * n).reshape(2 * p + 1, n).T
    Xs = z[:, :p]
    X = Xs + sd * z[:, p:2 * p]
    y = Xs @ beta + sd * z[:, 2 * p]
    Xc = np.column_stack([np.ones(n), X])
    ols = np.linalg.lstsq(Xc, y, rcond=None)[0][1:]
    return ols, tls_multi(X, y)

if __name__ == "__main__":
    x, y, _ = errors_in_variables(5000, 2.0, 0.7, 0.5, 1)
    print("OLS", ols_slope(x, y), "反向", reverse_slope(x, y), "TLS", tls(x, y), "Deming", deming(x, y, (0.5 / 0.7) ** 2))
    print("理论的衰减：2 × 1/(1+0.49) =", 2 / 1.49)
    print(prediction_mse())
    a, b = hedge_example()
    for name, k in [("B 对 A 的 OLS", ols_slope(a, b)), ("A 对 B 的 OLS 取倒数", reverse_slope(a, b)), ("TLS", tls(a, b)), ("Deming δ=2.25", deming(a, b, 2.25))]:
        print(name, round(k, 4), " 用 1/k 份 B 对冲 1 份 A 后的方差", round(hedged_var(a, b, 1 / k), 4))
