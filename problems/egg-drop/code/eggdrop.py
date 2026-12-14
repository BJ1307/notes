"""扔鸡蛋：k 个蛋、n 层楼，最坏情况最少扔几次。用两种独立的方法核对：按"扔 d 次能覆盖多少层"的递推，和直接的最坏情况动态规划。"""
from functools import lru_cache
from math import comb

import egg_exam as E


def covered_binomial(d, k):
    """f(d, k) = Σ_{i=1}^{k} C(d, i)。"""
    return sum(comb(d, i) for i in range(1, k + 1))


def worst_case_dp(k, n):
    """直接的定义：W(k, n) = min_x [1 + max(W(k − 1, x − 1), W(k, n − x))]，W(·, 0) = 0，W(1, n) = n。O(k n²)，只在 n 小时用。"""
    @lru_cache(maxsize=None)
    def W(kk, nn):
        if nn == 0:
            return 0
        if kk == 1:
            return nn
        return min(1 + max(W(kk - 1, x - 1), W(kk, nn - x)) for x in range(1, nn + 1))
    return W(k, n)


def two_egg_plan(n=100):
    """两个蛋时第一个蛋依次扔的楼层：间隔 d, d − 1, d − 2, ……"""
    d = E.min_drops(2, n)
    floors, cur, step = [], 0, d
    while cur < n:
        cur = min(n, cur + step)
        floors.append(cur)
        step -= 1
    return d, floors


def play(k, n, critical):
    """按最优策略扔蛋，critical 是最高的安全楼层（0..n；0 表示一楼就碎）。返回用了几次、找到的答案。"""
    lo, hi = 0, n          # 已知：lo 层安全，hi 层以上都没测；答案在 [lo, hi] 里
    drops = 0
    d = E.min_drops(k, n)
    while lo < hi:
        if k == 1:
            x = lo + 1
        else:
            x = min(hi, E.next_floor(lo, k, d))
        drops += 1
        d -= 1
        if x > critical:   # 碎了
            k -= 1
            hi = x - 1
        else:
            lo = x
    return drops, lo


def worst_case_of_plan(k, n):
    return max(play(k, n, c)[0] for c in range(n + 1))
