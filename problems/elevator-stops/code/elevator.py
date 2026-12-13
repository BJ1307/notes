"""电梯在你家楼层之前平均停几次（第 148 题）。
你从 1 楼进电梯，住 f 楼；另外 k 个人各自独立地按概率 p[j] 选一层下（默认在 2 到 n 楼里均匀）。
电梯只为让人下而停；问到你家之前（2 到 f − 1 楼）平均停几次。"""
from fractions import Fraction as F
from itertools import product


def uniform(n, exclude=()):
    """2 到 n 楼均匀（可以去掉某些楼层）。返回 {楼层: 概率}。"""
    floors = [j for j in range(2, n + 1) if j not in exclude]
    return {j: F(1, len(floors)) for j in floors}


def expected_stops(f, k, p):
    """线性期望：每一层 j < f 停的概率是 1 − (1 − p_j)^k，加起来。"""
    return sum(1 - (1 - p.get(j, 0)) ** k for j in range(2, f))


def brute(f, k, p):
    """枚举 k 个人所有的选法，精确算停的次数的分布 {次数: 概率} 和期望。"""
    dist = {}
    floors = list(p)
    for choice in product(floors, repeat=k):
        pr = F(1)
        for j in choice:
            pr *= p[j]
        stops = len({j for j in choice if j < f})
        dist[stops] = dist.get(stops, 0) + pr
    return dist, sum(s * q for s, q in dist.items())


def together(f, p):
    """变体：两个人是一起的（去同一层），就相当于一个人。"""
    return expected_stops(f, 1, p)


def weighted(n, weight):
    """变体：选楼层的概率和 weight(j) 成正比（比如高层住的人多）。"""
    w = {j: F(weight(j)) for j in range(2, n + 1)}
    s = sum(w.values())
    return {j: v / s for j, v in w.items()}
