"""一直掷骰子直到出现 4（第 154 题）：所有点数（包括最后那个 4）里最大值的期望。
关键：最大值 ≤ m（m ≥ 4）当且仅当在 {4, m+1, ..., 6} 里 4 最先出现，概率 1/(n − m + 1)。"""
from fractions import Fraction as F
import random


def cdf(m, n=6, t=4):
    """P(最大值 ≤ m)。m < t 时是 0（最后一个是 t）。"""
    if m < t:
        return F(0)
    return F(1, n - m + 1)


def dist(n=6, t=4):
    """最大值的分布 {m: 概率}。"""
    return {m: cdf(m, n, t) - cdf(m - 1, n, t) for m in range(t, n + 1)}


def emax(n=6, t=4):
    """E[最大值] = t + Σ_{m=t}^{n−1} P(最大值 > m)。"""
    return t + sum(1 - cdf(m, n, t) for m in range(t, n))


def emax_chain(n=6, t=4):
    """用“当前最大值”做状态的马尔可夫链核对。f(m)：现在最大值是 m（还没掷到 t）时最终最大值的期望。
    f(m) = (1/n) max(m, t) + (1/n) Σ_{r≠t} f(max(m, r))；r ≤ m 时留在 m，把这些项移到左边。"""
    f = {}
    for m in range(n, -1, -1):                      # m = 0 表示还没掷
        stay = sum(1 for r in range(1, n + 1) if r != t and r <= m)
        rhs = F(max(m, t), n) + sum(F(1, n) * f[r] for r in range(1, n + 1) if r != t and r > m)
        f[m] = rhs / (1 - F(stay, n))
    return f[0]


def rolls_given_even(n=6, t=4):
    """追问：已知直到出 t 为止所有点数都是偶数（t 是偶数），期望掷几次。
    把“掷到 t 或任何奇数”都当作停，停的概率每次 (1 + 奇数个数)/n，次数和停在哪个数独立。"""
    odd = sum(1 for r in range(1, n + 1) if r % 2)
    return F(n, 1 + odd)


def simulate(trials=200_000, n=6, t=4, seed=1):
    """返回 (平均最大值, 已知全是偶数时的平均次数)。"""
    rng = random.Random(seed)
    tot = 0
    cnt_even = 0
    len_even = 0
    for _ in range(trials):
        m = 0
        k = 0
        even = True
        while True:
            r = rng.randint(1, n)
            k += 1
            m = max(m, r)
            even &= (r % 2 == 0)
            if r == t:
                break
        tot += m
        if even:
            cnt_even += 1
            len_even += k
    return tot / trials, len_even / cnt_even


# ---------- 拓展 ----------

def emin_chain(n=6, t=4):
    """拓展 1：直到掷出 t 为止，所有点数（包括 t）里最小值的期望。状态 = 当前最小值（n + 1 表示还没掷）。"""
    f = {}
    for m in range(1, n + 2):
        stay = sum(1 for r in range(1, n + 1) if r != t and r >= m)
        rhs = F(min(m, t), n) + sum(F(1, n) * f[r] for r in range(1, n + 1) if r != t and r < m)
        f[m] = rhs / (1 - F(stay, n))
    return f[n + 1]


def emin_formula(t=4):
    """手算：最小值 ≥ m（m ≤ t）当且仅当 t 在 {1, …, m − 1, t} 里最先出现，概率 1/m；E = Σ_{m=1}^{t} 1/m。"""
    return sum(F(1, m) for m in range(1, t + 1))


def distinct_chain(n=6, t=4):
    """拓展 2：直到掷出 t 为止，掷出过的不同点数（包括 t）的个数的期望。状态 = 已经出现过的非 t 点数的集合。"""
    from functools import lru_cache
    others = [r for r in range(1, n + 1) if r != t]

    @lru_cache(maxsize=None)
    def g(S):
        stay = sum(1 for r in others if r in S)
        rhs = F(len(S) + 1, n) + sum(F(1, n) * g(S | frozenset([r])) for r in others if r not in S)
        return rhs / (1 - F(stay, n))
    return g(frozenset())
