"""拓展：两辆车有限时间的精确期望；随机游走创新高的次数。"""
import numpy as np
from math import comb


def two_cars_expected_groups(t, gap=1.0, lo=0.5, hi=1.5):
    """两辆车、间距 gap、速度独立均匀分布在 [lo, hi]（宽度 w）。后车在 t 之前追上 ⟺ v2 − v1 > gap/t。
    速度差 D 是 [−w, w] 上的三角分布，P(D > d) = (w − d)² / (2w²)（0 ≤ d ≤ w）。"""
    w = hi - lo
    d = gap / t
    p = (w - d) ** 2 / (2 * w * w) if d < w else 0.0
    return 2.0 - p


def records_random_walk_mean(n):
    """对称、连续步长的随机游走，起点算第一个记录，走 n 步后记录（创新高）次数的期望 (2n+1)C(2n,n)/4^n（Majumdar–Ziff）。"""
    return (2 * n + 1) * comb(2 * n, n) / 4 ** n


def records_sim(n, reps=20000, walk=True, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((reps, n))
    path = np.concatenate([np.zeros((reps, 1)), np.cumsum(x, 1)], 1) if walk else x
    run_max = np.maximum.accumulate(path, axis=1)
    rec = np.ones(reps) + (path[:, 1:] > run_max[:, :-1]).sum(1)
    return float(rec.mean())
