"""三个盒子扔球（第 153 题）：每个球随机落进 n 个盒子之一（等概率）。
落进空盒 +1，落进已经有球的盒子 −1。问：扔 2 个球的期望；球不限、随时可以停时的最优策略和期望。"""
from fractions import Fraction as F
from math import log
import random


def gain(n, j):
    """已经有 j 个盒子有球时，再扔一个的期望收益：空盒概率 (n − j)/n 得 +1，否则 −1。"""
    return F(n - 2 * j, n)


def fixed(n, k):
    """一定扔 k 个球的期望：2 E[有球的盒子数] − k，E[有球的盒子数] = n (1 − (1 − 1/n)^k)。"""
    D = n * (1 - (1 - F(1, n)) ** k)
    return 2 * D - k


def optimal(n):
    """球不限、随时停：从“有 j 个盒子有球”出发的最优期望 W[j]。
    继续扔：以 (n − j)/n 到 j + 1 并 +1，以 j/n 留在 j 并 −1。
    W[j] = max(0, 值)，留在原地的部分解方程：W = (n−j)/n (1 + W[j+1]) + j/n (−1 + W) → W = (n − j + (n−j) W[j+1] − j)/(n − j)。"""
    W = [F(0)] * (n + 1)
    for j in range(n - 1, -1, -1):
        cont = (F(n - 2 * j) + (n - j) * W[j + 1]) / (n - j)
        W[j] = max(F(0), cont)
    return W[0], W


def formula(n):
    """闭式：只要 j < n/2 就扔，每个“多一个有球的盒子”的阶段净赚 1 − j/(n − j) = (n − 2j)/(n − j)。"""
    return sum(F(n - 2 * j, n - j) for j in range((n + 1) // 2))


def limit_ratio():
    """n 很大时 V(n)/n → ∫_0^{1/2} (1 − 2x)/(1 − x) dx = 1 − ln 2。"""
    return 1 - log(2)


def simulate(n=3, trials=200_000, seed=1):
    """按“有球的盒子数 < n/2 就继续扔”模拟。"""
    rng = random.Random(seed)
    tot = 0
    for _ in range(trials):
        full = set()
        s = 0
        while 2 * len(full) < n:
            b = rng.randrange(n)
            s += 1 if b not in full else -1
            full.add(b)
        tot += s
    return tot / trials


# ---------- 追问（CK 面经）：5 个篮子，第 i 个最多放 i 个球 ----------

def capacity_game(caps=(1, 2, 3, 4, 5)):
    """球随机落进 len(caps) 个篮子之一；篮子没满 +1（留下），满了弹出 −1。随时可以停。
    返回 (最优期望, 只要满的篮子数 < 没满的篮子数就扔 的期望, 各阶段平均扔几次, 停下时哪几个篮子满的概率)。
    篮子满了不会变空，所以“再扔一个的期望”只会越来越小：一步向前看就是最优。"""
    from functools import lru_cache
    k = len(caps)

    def full(s):
        return sum(1 for i, c in enumerate(caps) if s[i] >= c)

    @lru_cache(maxsize=None)
    def opt(s):
        f = full(s)
        if f == k:
            return F(0)
        a = F(-f, k)                                   # 弹出：−1，状态不变
        for i, c in enumerate(caps):
            if s[i] < c:
                t = list(s); t[i] += 1
                a += F(1, k) * (1 + opt(tuple(t)))
        return max(F(0), a / (1 - F(f, k)))            # W = a + (f/k)W

    def rule(s):
        return 2 * full(s) < k                         # 满的少于没满的：再扔一个期望为正

    @lru_cache(maxsize=None)
    def stats(s):
        """按规则玩：返回 (期望得分, 各阶段扔的次数（按满的篮子数分）, 停下时满的篮子集合的分布)。"""
        f = full(s)
        if not rule(s):
            return F(0), (F(0),) * k, {tuple(i + 1 for i in range(k) if s[i] >= caps[i]): F(1)}
        stay = F(f, k)
        val = F(-f, k)
        ph = [F(0)] * k
        ph[f] += 1
        dist = {}
        for i, c in enumerate(caps):
            if s[i] < c:
                t = list(s); t[i] += 1
                v, p, d = stats(tuple(t))
                val += F(1, k) * (1 + v)
                ph = [x + F(1, k) * y for x, y in zip(ph, p)]
                for key, pr in d.items():
                    dist[key] = dist.get(key, F(0)) + F(1, k) * pr
        # 弹出时状态不变：X = a + stay·X  →  X = a/(1 − stay)
        val /= (1 - stay)
        ph = tuple(x / (1 - stay) for x in ph)
        dist = {key: pr / (1 - stay) for key, pr in dist.items()}
        return val, ph, dist

    start = (0,) * k
    v, ph, dist = stats(start)
    return opt(start), v, ph, dist


# ---------- 拓展 ----------

def optimal_penalty(n, c):
    """拓展 1：落进有球的盒子罚 −c。动态规划：W_j = max(0, (n − j − c j)/(n − j) + W_{j+1})（停留的部分已解出）。"""
    c = F(c)
    W = [F(0)] * (n + 1)
    for j in range(n - 1, -1, -1):
        W[j] = max(F(0), F(n - j) / (n - j) - c * F(j, n - j) + W[j + 1])
    return W[0]


def penalty_formula(n, c):
    """手算：只在 j < n/(1 + c) 时继续，每段净赚 (n − (1 + c) j)/(n − j)。"""
    c = F(c)
    return sum(((n - (1 + c) * j) / (n - j) for j in range(n) if (1 + c) * j < n), F(0))


def blind_best(n):
    """拓展 2：看不到球落在哪（也看不到每个球的得分），只能事先定扔几个：找最好的 k。"""
    best = max(range(0, 4 * n + 2), key=lambda k: fixed(n, k))
    return best, fixed(n, best)
