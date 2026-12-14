"""第 357 题：真实关系有截距，拟合时漏掉截距，斜率的偏差。"""
import numpy as np


def fit_origin(x, y):
    return np.sum(x * y) / np.sum(x * x)


def fit_ols(x, y):
    xc = x - x.mean()
    return np.sum(xc * (y - y.mean())) / np.sum(xc * xc)


def bias_given_x(x, alpha):
    """给定 x 时，不带截距的斜率的偏差 α Σx / Σx²。"""
    return alpha * np.sum(x) / np.sum(x * x)


def bias_population(alpha, mu, sd):
    """样本很大时的极限：α E[x] / E[x²] = α μ / (μ² + σ²)。"""
    return alpha * mu / (mu ** 2 + sd ** 2)


def toy():
    x = np.array([1.0, 2.0, 3.0])
    y = np.ones(3)                       # α = 1，β = 0，没有噪声
    return x, y


def mc_fixed_x(alpha=3.0, beta=1.0, mu=2.0, sd=1.0, n=50, reps=20000, seed=0):
    """固定一组 x，反复抽噪声：两种拟合的斜率平均，和给定 x 的偏差公式比较。"""
    rng = np.random.default_rng(seed)
    x = rng.normal(mu, sd, n)
    o, w = [], []
    for _ in range(reps):
        y = alpha + beta * x + rng.normal(0, 1, n)
        o.append(fit_origin(x, y)); w.append(fit_ols(x, y))
    o, w = np.array(o), np.array(w)
    return dict(origin_mean=float(o.mean()), origin_se=float(o.std() / np.sqrt(reps)),
                ols_mean=float(w.mean()), ols_se=float(w.std() / np.sqrt(reps)),
                formula=float(beta + bias_given_x(x, alpha)))


def large_n(alpha=3.0, beta=1.0, mu=2.0, sd=1.0, ns=(20, 200, 2000, 20000), reps=200, seed=1):
    """样本量变大：每个样本量重复 reps 次（每次重新抽 x 和噪声），记两种斜率的平均和标准差。
    不带截距的斜率的平均收敛到 β + α μ/(μ² + σ²)，不是 β（不一致）；带截距的平均一直在 β 附近。"""
    rng = np.random.default_rng(seed)
    out = {}
    for n in ns:
        o, w = [], []
        for _ in range(reps):
            x = rng.normal(mu, sd, n)
            y = alpha + beta * x + rng.normal(0, 1, n)
            o.append(fit_origin(x, y)); w.append(fit_ols(x, y))
        out[n] = (float(np.mean(o)), float(np.std(o)), float(np.mean(w)), float(np.std(w)))
    return out, beta + bias_population(alpha, mu, sd)


def bias_vs_mean(alpha=3.0, sd=1.0, mus=np.linspace(-4, 4, 161)):
    return mus, np.array([bias_population(alpha, m, sd) for m in mus])
