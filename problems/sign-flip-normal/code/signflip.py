"""Y = X Z β + e（第 199 题）：X ~ N(μ, σx²)，Z = ±1 各 1/2，e ~ N(0, σe²)，三者独立。
纸笔结论：μ = 0 时 XZ 和 X 同分布（正态关于 0 对称，随机翻号不改变分布），XZ 和 e 独立，所以 Y ~ N(0, β²σx² + σe²)。
μ ≠ 0 时 XZ 是 N(μ, σ²) 和 N(−μ, σ²) 各一半的混合，四阶累积量 −2μ⁴ ≠ 0，Y 不是正态。
估计 β：E[Y | X] = 0，所以 OLS 斜率是 0；用 E[Y² | X] = β²X² + σe²（Y² 对 X² 回归）或混合模型的 MLE（EM）只能估出 |β|。
代码只用来核对。"""
import numpy as np


def simulate(n, beta=1.5, mu=0.0, sx=1.0, se=0.5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(mu, sx, n)
    Z = rng.choice([-1.0, 1.0], n)
    e = rng.normal(0, se, n)
    return X, X * Z * beta + e


def fourth_cumulant_W(mu, sx=1.0):
    """W = XZ：E[W] = 0，E[W²] = μ² + σ²，E[W⁴] = μ⁴ + 6μ²σ² + 3σ⁴，四阶累积量 E[W⁴] − 3E[W²]² = −2μ⁴。"""
    m2 = mu ** 2 + sx ** 2
    m4 = mu ** 4 + 6 * mu ** 2 * sx ** 2 + 3 * sx ** 4
    return m4 - 3 * m2 ** 2


def density_Y(y, beta=1.5, mu=0.0, sx=1.0, se=0.5):
    """Y 的密度：两个正态 N(±βμ, β²σx² + σe²) 各一半。"""
    s2 = beta ** 2 * sx ** 2 + se ** 2
    g = lambda m: np.exp(-(y - m) ** 2 / (2 * s2)) / np.sqrt(2 * np.pi * s2)
    return 0.5 * g(beta * mu) + 0.5 * g(-beta * mu)


def ols_slope(X, Y):
    Xc = X - X.mean()
    return float((Xc * (Y - Y.mean())).sum() / (Xc ** 2).sum())


def square_regression(X, Y):
    """Y² 对 X² 做 OLS：斜率估 β²，截距估 σe²。返回 (|β| 的估计, σe² 的估计)。"""
    a, b = X ** 2, Y ** 2
    ac = a - a.mean()
    slope = float((ac * (b - b.mean())).sum() / (ac ** 2).sum())
    inter = float(b.mean() - slope * a.mean())
    return float(np.sqrt(max(slope, 0.0))), inter


def em(X, Y, beta0=1.0, se0=1.0, iters=200):
    """把 Z 当成缺失数据的 EM。E 步：w = P(Z = 1 | X, Y) = 1/(1 + exp(−2βXY/σe²))；
    M 步：β = Σ(2w − 1)XY / ΣX²，σe² = 平均的期望残差平方。返回 (β, σe)。"""
    b, s2 = beta0, se0 ** 2
    for _ in range(iters):
        w = 1 / (1 + np.exp(np.clip(-2 * b * X * Y / s2, -700, 700)))
        b = float(((2 * w - 1) * X * Y).sum() / (X ** 2).sum())
        s2 = float((w * (Y - b * X) ** 2 + (1 - w) * (Y + b * X) ** 2).mean())
    return b, float(np.sqrt(s2))


def estimator_spread(reps=200, n=500, beta=1.5, seed=10):
    """重复模拟：三种估计的均值和标准差（只用来比较效率）。"""
    out = {"ols": [], "sq": [], "em": []}
    for r in range(reps):
        X, Y = simulate(n, beta=beta, seed=seed + r)
        out["ols"].append(ols_slope(X, Y))
        out["sq"].append(square_regression(X, Y)[0])
        out["em"].append(abs(em(X, Y)[0]))
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in out.items()}


# ---------- 拓展 ----------

def simulate_p(n, beta=1.5, p=0.7, sx=1.0, se=0.5, seed=0):
    """拓展 1：Z 以概率 p 取 1、1 − p 取 −1。"""
    rng = np.random.default_rng(seed)
    X = rng.normal(0, sx, n)
    Z = np.where(rng.random(n) < p, 1.0, -1.0)
    return X, X * Z * beta + rng.normal(0, se, n)


def identify_p(X, Y):
    """拓展 1：OLS 斜率估 β(2p − 1)，平方回归估 |β|。返回 (β(2p−1) 的估计, |β| 的估计, |2p − 1| 的估计)。"""
    b1 = ols_slope(X, Y)
    b2, _ = square_regression(X, Y)
    return b1, b2, abs(b1) / b2


def corr_squares(beta=1.5, sx=1.0, se=0.5):
    """拓展 2：μ = 0 时 Corr(X², Y²) = β²σx² / (β²σx² + σe²)。"""
    return beta ** 2 * sx ** 2 / (beta ** 2 * sx ** 2 + se ** 2)
