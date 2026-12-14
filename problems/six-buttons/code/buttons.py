"""六个按钮（3 个 +1、3 个 −1），每轮可以同时按任意若干个，只看到这一轮的总收益。

一种“情况” = 哪几个按钮是 +1（6 个里选 3 个，一共 C(6,3) = 20 种，事先等可能）。
一轮按下集合 T，在情况 a 下收益 = T 里 +1 按钮个数 − T 里 −1 按钮个数。
看到总收益后，和它矛盾的情况被排除；剩下的情况仍然等可能（贝叶斯更新）。"""
from functools import lru_cache
from itertools import combinations
from math import comb


def cases(n=6, g=3):
    """所有可能的情况，用位掩码表示：第 i 位是 1 表示按钮 i 是 +1。"""
    return [sum(1 << i for i in c) for c in combinations(range(n), g)]


def payoff(T, a, n=6):
    """按下集合 T（位掩码），情况 a 下的收益。"""
    good = bin(T & a).count("1")
    return good - (bin(T).count("1") - good)


def round2_value(S, n=6, g=3):
    """第一轮按 S，看到总收益后第二轮最优地按，第二轮收益的期望。
    第二轮最优：每个按钮按“剩下的情况里它的平均收益是否为正”决定按不按。"""
    cs = cases(n, g)
    groups = {}
    for a in cs:
        groups.setdefault(payoff(S, a, n), []).append(a)
    total = 0
    for grp in groups.values():                          # 每一种观察到的总收益
        for i in range(n):                               # 按钮 i 在这组情况里的收益之和
            s = sum(1 if a >> i & 1 else -1 for a in grp)
            total += max(0, s)                           # 平均为正才按
    return total / len(cs)


def by_size(n=6, g=3):
    """按第一轮按的按钮个数 k 分组：第二轮期望（对称性：同样个数的集合都一样）。"""
    return {k: round2_value((1 << k) - 1, n, g) for k in range(n + 1)}


def hyper_formula(k, n=6, g=3):
    """公式：第一轮按 k 个，其中 +1 个数 G 服从超几何分布，第二轮期望 = E|2G − k|。"""
    return sum(comb(g, j) * comb(n - g, k - j) * abs(2 * j - k) for j in range(k + 1)) / comb(n, k)


def best_value(rounds, n=6, g=3):
    """所有自适应策略里，rounds 轮总收益期望的最大值（精确动态规划）。
    状态 = 还没被排除的情况集合；每轮枚举 2^n 种按法和每一种观察。"""
    cs = cases(n, g)

    @lru_cache(maxsize=None)
    def V(state, left):                                  # 返回收益之和（没有除以情况数）
        if left == 0:
            return 0
        best = None
        for T in range(1 << n):
            groups = {}
            now = 0
            for a in state:
                p = payoff(T, a, n)
                now += p
                groups.setdefault(p, []).append(a)
            val = now + sum(V(tuple(grp), left - 1) for grp in groups.values())
            if best is None or val > best:
                best = val
        return best

    return V(tuple(cs), rounds) / len(cs)


def play(S, a, n=6):
    """本题的策略：第一轮按 S；总收益 > 0 再按 S，否则按 S 的补集。返回 (第一轮, 第二轮)。"""
    r1 = payoff(S, a, n)
    T = S if r1 > 0 else ((1 << n) - 1) ^ S
    return r1, payoff(T, a, n)


# ---------- 追问：每个按钮独立地一半好、一半坏 ----------

def iid_dist(s):
    """第一轮按 s 个按钮，X = s 个独立 ±1 的和：返回 {X: 概率}（分数）。"""
    from fractions import Fraction as F
    from math import comb
    return {2 * h - s: F(comb(s, h), 2 ** s) for h in range(s + 1)}


def iid_value(s):
    """独立版本：第二轮在 X > 0 时再按同样 s 个，否则不按。两轮总收益 T = X + X·1{X>0}，返回 (E[T], Var[T])。
    没按过的按钮期望是 0，按不按都不改变期望，只加方差，所以不按。"""
    d = iid_dist(s)
    t = {x: (2 * x if x > 0 else x) for x in d}
    m = sum(p * t[x] for x, p in d.items())
    v = sum(p * t[x] ** 2 for x, p in d.items()) - m * m
    return m, v


def four_rounds_simple():
    """拓展 2：一个手算得出来的 4 轮策略。
    第 1 轮按 1、2、3 号。看到 ±3：全知道了，之后 3 轮每轮按 3 个好的。
    看到 ±1：好的多的那一半（记作 A，里面 2 好 1 坏）。第 2 轮按 A 里的前两个：
      总和 +2 → 这两个都好、A 的第三个坏，第 3、4 轮按这两个（各 +2）；
      总和 0 → 前两个一好一坏、A 的第三个好，第 3、4 轮只按 A 的第三个（各 +1）。
    返回 20 种情况的平均总收益。"""
    total = 0
    for a in cases():
        r1 = payoff(0b000111, a)
        if abs(r1) == 3:
            total += r1 + 3 * 3
            continue
        A = [0, 1, 2] if r1 > 0 else [3, 4, 5]
        two = (1 << A[0]) | (1 << A[1])
        r2 = payoff(two, a)
        later = two if r2 == 2 else (1 << A[2])
        total += r1 + r2 + 2 * payoff(later, a)
    return total / len(cases())
