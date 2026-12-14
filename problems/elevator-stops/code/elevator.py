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


# ---------- 拓展 ----------

def variance_uniform(n, f, k):
    """拓展 1：均匀时停的次数的方差。a = 一层停的概率，b = 两层都停的概率（容斥）：
    Var = m·a(1 − a) + m(m − 1)(b − a²)，m = f − 2。"""
    p = F(1, n - 1)
    m = f - 2
    a = 1 - (1 - p) ** k
    b = 1 - 2 * (1 - p) ** k + (1 - 2 * p) ** k
    return m * a * (1 - a) + m * (m - 1) * (b - a * a)


def brute_variance(f, k, p):
    dist, e = brute(f, k, p)
    return sum(s * s * q for s, q in dist.items()) - e * e


def with_callers(n, f, k, r):
    """拓展 2：电梯向上走，你家之前每一层 j 独立地以概率 r 有一个人在等，他上来后在 j + 1 到 n 楼里均匀选一层。
    j 层不停，当且仅当：原来的 k 个人都不选 j、j 层没人等、下面每一层上来的人都不选 j。"""
    p = F(1, n - 1)
    tot = F(0)
    for j in range(2, f):
        none = (1 - p) ** k * (1 - r)
        for i in range(2, j):
            none *= 1 - r * F(1, n - i)
        tot += 1 - none
    return tot


def with_callers_brute(n, f, k, r):
    """拓展 2 的精确枚举：k 个人的选法 × 每层有没有人等 × 等的人去哪层。"""
    from itertools import product as prod
    lower = list(range(2, f))
    tot = F(0)
    for choice in prod(range(2, n + 1), repeat=k):
        pc = F(1, (n - 1) ** k)
        for waits in prod([0, 1], repeat=len(lower)):
            pw = F(1)
            for w in waits:
                pw *= r if w else 1 - r
            riders = [i for i, w in zip(lower, waits) if w]
            for dests in prod(*[range(i + 1, n + 1) for i in riders]):
                pd = F(1)
                for i in riders:
                    pd /= n - i
                stops = {j for j in choice if j < f} | set(riders) | {d for d in dests if d < f}
                tot += pc * pw * pd * len(stops)
    return tot
