"""用随机点估计 π：命中率、标准差、需要多少点；两种减小方差的办法（对 √(1 − x²) 取平均、对偶变量）。只用来核对页面。"""
import math

import numpy as np

P = math.pi / 4
SD1 = 4 * math.sqrt(P * (1 - P))                     # 单个点的估计量 4·1{命中} 的标准差 = √(π(4 − π))
SD_CURVE = math.sqrt(16 * (2 / 3) - math.pi ** 2)     # 单个点的 4√(1 − U²) 的标准差


def repeat(n, R=2000, seed=0):
    """重复 R 次"用 n 个点估计"，返回 R 个估计值。"""
    rng = np.random.default_rng(seed)
    hits = rng.binomial(n, P, size=R)   # 命中数服从二项分布，和逐点模拟等价
    return 4 * hits / n


def running(n, seed=0):
    """一条序列：前 k 个点的估计，k = 1..n。"""
    rng = np.random.default_rng(seed)
    x, y = rng.random(n), rng.random(n)
    hit = (x * x + y * y <= 1.0)
    return 4 * np.cumsum(hit) / np.arange(1, n + 1)


def n_needed(eps, z=1.96):
    """误差不超过 eps 的概率约为 95% 需要的点数。"""
    return math.ceil((z * SD1 / eps) ** 2)


def curve_estimator(n, seed=0, antithetic=False):
    """π/4 = ∫₀¹ √(1 − x²) dx：对均匀的 U 取 4√(1 − U²) 的平均。antithetic=True 时用 U 和 1 − U 成对。"""
    rng = np.random.default_rng(seed)
    if antithetic:
        u = rng.random(n // 2)
        vals = 2 * (np.sqrt(1 - u * u) + np.sqrt(1 - (1 - u) ** 2))
    else:
        u = rng.random(n)
        vals = 4 * np.sqrt(1 - u * u)
    return vals.mean(), vals.std(ddof=1) / math.sqrt(len(vals))


def antithetic_sd_per_point(m=2_000_000, seed=1):
    """对偶变量：每对 (U, 1 − U) 用掉 2 个随机数，按"每个随机数"折算的标准差。"""
    rng = np.random.default_rng(seed)
    u = rng.random(m)
    pair = 2 * (np.sqrt(1 - u * u) + np.sqrt(1 - (1 - u) ** 2))
    return pair.std() * math.sqrt(2)
