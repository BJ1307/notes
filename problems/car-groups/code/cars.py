"""第 28 题：单车道上的 n 辆车，速度独立同分布（连续分布），追上前车后只能跟着走。最后会有几个车队？

约定：speeds[0] 是最前面的车，speeds[n−1] 是最后面的车。
结论：第 k 辆车（从前往后数）是车队的"头车"，当且仅当它比前面所有车都慢（前缀最小值）。
所以车队数 = 前缀最小值的个数，期望 H_n = 1 + 1/2 + … + 1/n。
"""
import math
from fractions import Fraction
from itertools import permutations

import numpy as np


def leaders(speeds):
    """从前往后扫一遍，记住"到目前为止最慢的速度"；比它还慢的车就是新车队的头车。O(n)。"""
    out, slowest = [], math.inf
    for k, v in enumerate(speeds):
        if v < slowest:              # 比前面所有车都慢：前面没有车能挡住它，它自己成为头车
            out.append(k)
            slowest = v
    return out


def count_groups(speeds):
    return len(leaders(speeds))


def group_of(speeds):
    """每辆车最后属于哪个车队（用头车的编号表示）：就是"它和它前面所有车里最慢的那辆"。"""
    lead, slowest, out = -1, math.inf, []
    for k, v in enumerate(speeds):
        if v < slowest:
            lead, slowest = k, v
        out.append(lead)
    return out


def positions_at(x0, speeds, t):
    """t 时刻每辆车的位置。x0[0] > x0[1] > …（前面的车位置更大）。

    公式：x_k(t) = min_{j ≤ k} (x0_j + v_j·t)。第 k 辆车不能超过前面任何一辆车，又以自己的速度自由行驶，
    所以它的位置就是"自己自由行驶的位置"和"前面每辆车（它们也受同样的限制）的位置"中最小的那个。
    位置相同的车已经连在一起，属于同一个车队。
    """
    free = np.asarray(x0, float) + np.asarray(speeds, float) * t
    return np.minimum.accumulate(free)


def groups_at(x0, speeds, t, tol=1e-9):
    """t 时刻的车队数：从前往后，位置和前一辆车不同（差距大于 tol）就开始一个新车队。"""
    x = positions_at(x0, speeds, t)
    return 1 + int(np.sum(np.abs(np.diff(x)) > tol))


def harmonic(n, exact=False):
    """调和数 H_n = Σ 1/k。exact=True 时用分数精确计算。"""
    if exact:
        return sum(Fraction(1, k) for k in range(1, n + 1))
    return sum(1.0 / k for k in range(1, n + 1))


def variance(n):
    """车队数的方差。第 k 辆车是头车的指示变量 I_k 互相独立、P(I_k = 1) = 1/k，所以 Var = Σ (1/k)(1 − 1/k)。"""
    return sum((1.0 / k) * (1 - 1.0 / k) for k in range(1, n + 1))


def distribution(n):
    """精确分布 P(K = m) = c(n, m) / n!，c 是（无符号）第一类 Stirling 数：
    递推 c(n, m) = c(n−1, m−1) + (n−1)·c(n−1, m)。含义：在 n − 1 辆车的队伍最后面再加一辆车，
    它在 n 辆车里的快慢排名有 n 种可能：只有"最慢"这 1 种让它成为新的头车（车队数 +1），其余 n − 1 种不改变车队数；
    而前 n − 1 辆车的车队只取决于它们之间的相对快慢，不受新车影响。返回 Fraction 列表，下标 m = 0..n。"""
    c = [[0] * (n + 1) for _ in range(n + 1)]
    c[0][0] = 1
    for i in range(1, n + 1):
        for m in range(1, i + 1):
            c[i][m] = c[i - 1][m - 1] + (i - 1) * c[i - 1][m]
    total = math.factorial(n)
    return [Fraction(c[n][m], total) for m in range(n + 1)]


def brute_distribution(n):
    """把 n 个速度的所有 n! 种排列都试一遍（速度只有相对大小重要），数车队数。只用于小 n 验证。"""
    counts = [0] * (n + 1)
    for perm in permutations(range(n)):
        counts[count_groups(perm)] += 1
    total = math.factorial(n)
    return [Fraction(c, total) for c in counts]


def monte_carlo(n, trials=100000, seed=0, dist="uniform"):
    """随机抽速度，数车队数，返回 (平均, 方差)。dist 可以是 uniform / exponential / lognormal：结果和分布无关。"""
    rng = np.random.default_rng(seed)
    if dist == "uniform":
        v = rng.random((trials, n))
    elif dist == "exponential":
        v = rng.exponential(1.0, (trials, n))
    else:
        v = rng.lognormal(0.0, 1.0, (trials, n))
    prefix_min = np.minimum.accumulate(v, axis=1)
    is_leader = np.ones((trials, n), bool)
    is_leader[:, 1:] = v[:, 1:] < prefix_min[:, :-1]          # 比前面的最小值还小，就是头车
    k = is_leader.sum(1)
    return k.mean(), k.var(ddof=1)


def car_fleet(target, position, speed):
    """LeetCode 853 的版本：路有终点 target，问有几个车队到达终点（在终点之前追上才算合并）。
    按位置从前往后排，算每辆车单独开到终点要多久；如果比前面那个车队的到达时间还短，就会在终点前追上、并入它。"""
    cars = sorted(zip(position, speed), reverse=True)        # 位置大的在前
    fleets, last_time = 0, -1.0
    for p, s in cars:
        t = (target - p) / s
        if t > last_time:                                     # 追不上前面的车队：自己成为新车队
            fleets += 1
            last_time = t
    return fleets
