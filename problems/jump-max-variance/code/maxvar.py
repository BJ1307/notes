"""第 359 题：取值在 [-1, 1] 的随机变量，方差最大是多少，以及谁能达到。"""
import numpy as np
from scipy.optimize import minimize


def var_discrete(x, p):
    m = np.dot(p, x)
    return float(np.dot(p, x * x) - m * m)


def random_distributions(k=4000, support=5, seed=0):
    """随机生成 k 个支撑在 [-1, 1] 上若干点的离散分布，返回每个的 (均值, 方差)。"""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(k):
        x = rng.uniform(-1, 1, support)
        if rng.random() < 0.3:                       # 一部分故意把点放在端点附近
            x = np.sign(x) * (1 - rng.random(support) ** 4)
        p = rng.dirichlet(np.ones(support) * rng.choice([0.2, 1, 5]))
        out.append((float(np.dot(p, x)), var_discrete(x, p)))
    return np.array(out)


def maximize_on_grid(grid=np.linspace(-1, 1, 41), starts=20, seed=1):
    """在固定的格点上优化概率向量，最大化方差。方差对 p 是凹函数，局部最优就是全局最优。"""
    rng = np.random.default_rng(seed)
    best = None
    cons = ({"type": "eq", "fun": lambda p: p.sum() - 1},)
    for _ in range(starts):
        p0 = rng.dirichlet(np.ones(len(grid)))
        r = minimize(lambda p: -var_discrete(grid, p), p0, bounds=[(0, 1)] * len(grid), constraints=cons, method="SLSQP")
        if best is None or -r.fun > best[0]:
            best = (-r.fun, r.x)
    v, p = best
    big = {float(g): float(q) for g, q in zip(grid, p) if q > 1e-4}
    return v, big


def bhatia_davis(m, a=-1.0, b=1.0):
    return (b - m) * (m - a)


def examples():
    """几个常见分布的方差。"""
    rows = []
    rows.append(("各以 1/2 取 -1 和 1", 1.0))
    rows.append(("[-1, 1] 上均匀", 1 / 3))
    rows.append(("各以 1/3 取 -1、0、1", 2 / 3))
    rows.append(("以 0.9 取 1、0.1 取 -1", var_discrete(np.array([1.0, -1.0]), np.array([0.9, 0.1]))))
    return rows
