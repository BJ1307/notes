"""五枚硬币和重抛券（第 178 题）。硬币的两面是 (1,10)、(2,9)、(3,8)、(4,7)、(5,6)，抛一次拿朝上数字之和。
每枚硬币 (k, 11 − k) 的“差”是 g = 11 − 2k：9、7、5、3、1。重抛券让你把低的一面换成重新抛一次。
纸笔结论：期望 27.5；提前分配 5 张券时放 2、2、1、0、0，多赚 7.25；看过结果再用 1 张券多赚 227/64 ≈ 3.55；
无限张多赚 12.5；1 美元一张时买 4 张（第 5 张只值 0.98）。代码只用来核对。"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product

COINS = [(1, 10), (2, 9), (3, 8), (4, 7), (5, 6)]
GAPS = [b - a for a, b in COINS]                       # 9, 7, 5, 3, 1


def base_value():
    return sum(F(a + b, 2) for a, b in COINS)


def advance_gain(g, c):
    """一枚差为 g 的硬币提前分到 c 张券：低就重抛，最多 c 次。最后是高面的概率 1 − 2^{−(c+1)}，比不重抛多 g(½ − 2^{−(c+1)})。"""
    return g * (F(1, 2) - F(1, 2 ** (c + 1)))


def best_advance(k=5):
    """贪心：第 c 张券放在差为 g 的硬币上的边际价值是 g/2^{c+1}，每枚硬币上递减，所以每次挑边际最大的。"""
    alloc = [0] * len(GAPS)
    for _ in range(k):
        i = max(range(len(GAPS)), key=lambda j: GAPS[j] * F(1, 2 ** (alloc[j] + 2)))
        alloc[i] += 1
    return alloc, sum(advance_gain(g, c) for g, c in zip(GAPS, alloc))


@lru_cache(maxsize=None)
def _flex(low, k):
    """看过结果再用：low 是还朝下（低面）的硬币的差（从大到小），还剩 k 张券。每次挑一枚低的重抛。"""
    if k == 0 or not low:
        return F(0)
    best = F(0)
    for i, g in enumerate(low):
        rest = low[:i] + low[i + 1:]
        best = max(best, F(1, 2) * (g + _flex(rest, k - 1)) + F(1, 2) * _flex(low, k - 1))
    return best


def flexible_gain(k):
    """k 张灵活的券带来的期望增加：对 32 种开局取平均。"""
    tot = F(0)
    for pat in product([0, 1], repeat=len(GAPS)):
        low = tuple(g for g, p in zip(GAPS, pat) if p == 0)
        tot += _flex(low, k)
    return tot / 2 ** len(GAPS)


def one_coupon_formula():
    """1 张灵活的券：重抛差最大的那枚低硬币，期望增加 ½ × E[最大的低差] = ½(9/2 + 7/4 + 5/8 + 3/16 + 1/32)。"""
    return F(1, 2) * sum(F(g, 2 ** (i + 1)) for i, g in enumerate(GAPS))


def infinite_gain():
    return sum(F(g, 2) for g in GAPS)


def how_many_to_buy(price=1):
    """边际价值 ≥ 价格就买。"""
    k = 0
    while flexible_gain(k + 1) - flexible_gain(k) >= price:
        k += 1
    return k


# ---------- 拓展 ----------

def batch_gain(k):
    """拓展 1：看过开局，但要一次性把 k 张券分给低面的硬币（看不到重抛结果）。
    低面硬币上第 c 张券的边际是 g/2^c（第 1 张 g/2），每枚递减，贪心最优；对 32 种开局取平均。"""
    tot = F(0)
    for pat in product([0, 1], repeat=len(GAPS)):
        low = [g for g, p in zip(GAPS, pat) if p == 0]
        marg = sorted((F(g, 2 ** c) for g in low for c in range(1, k + 1)), reverse=True)
        tot += sum(marg[:k])
    return tot / 2 ** len(GAPS)


def needed_dist(nmax=40):
    """拓展 2：无限张时一共要用几张。每枚硬币要的张数 X 满足 P(X = k) = 2^{−(k+1)}，五枚独立相加。
    负二项：P(N = n) = C(n + 4, 4) / 2^{n+5}。"""
    from math import comb
    return {n: F(comb(n + 4, 4), 2 ** (n + 5)) for n in range(nmax + 1)}


def needed_dist_brute(nmax=12):
    """逐枚卷积核对。"""
    one = {k: F(1, 2 ** (k + 1)) for k in range(nmax + 1)}
    d = {0: F(1)}
    for _ in range(5):
        nd = {}
        for a, pa in d.items():
            for b, pb in one.items():
                if a + b <= nmax:
                    nd[a + b] = nd.get(a + b, 0) + pa * pb
        d = nd
    return d
