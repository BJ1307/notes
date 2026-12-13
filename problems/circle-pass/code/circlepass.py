"""围圈传牌（第 212 题）：n 个人围一圈，每人一张牌，同时各自以 1/2 传给左边或右边。
纸笔结论：你手里没牌，当且仅当左边的人往左传、右边的人往右传（都背着你），概率 1/4。期望 n/4 = 25 人。
方差：相邻两人的事件独立；隔一个人的两人不可能同时为空（中间那人只能往一边传），协方差 −1/16；所以方差 n/16，n = 100 时标准差 2.5。
代码只用来核对。"""
from fractions import Fraction as F
from itertools import product


def expected_empty(n):
    return F(n, 4)


def variance_empty(n):
    """n ≥ 5：n·(1/4)(3/4) + 2n·(−1/16) = n/16。"""
    return F(n, 16)


def brute(n):
    """穷举 2^n 种传法（小 n）：返回 (空手人数的期望, 方差)。d = 0 往左（给 i − 1），1 往右（给 i + 1）。"""
    tot = F(0); tot2 = F(0)
    for d in product((0, 1), repeat=n):
        e = sum(1 for i in range(n) if d[(i - 1) % n] == 0 and d[(i + 1) % n] == 1)
        tot += e; tot2 += e * e
    N = 2 ** n
    m = tot / N
    return m, tot2 / N - m * m


def distribution(n):
    """空手人数的精确分布（转移矩阵）。第 i 个人空手 ⇔ d[i−1] = 左 且 d[i+1] = 右。
    固定 d[0]、d[1]，沿圈往后走，状态是最近两个人的方向和已经确定的空手人数。"""
    dist = {}
    for d0, d1 in product((0, 1), repeat=2):
        states = {(d0, d1): {0: F(1)}}                     # (d[i−1], d[i]) → {空手人数: 概率权重}
        for i in range(2, n):
            new = {}
            for (a, b), poly in states.items():
                for c in (0, 1):
                    add = 1 if (a == 0 and c == 1) else 0   # 第 i − 1 个人：左邻 a 往左、右邻 c 往右
                    tgt = new.setdefault((b, c), {})
                    for k, p in poly.items():
                        tgt[k + add] = tgt.get(k + add, F(0)) + p
            states = new
        for (a, b), poly in states.items():                 # a = d[n−2]，b = d[n−1]
            add = (1 if (a == 0 and d0 == 1) else 0) + (1 if (b == 0 and d1 == 1) else 0)  # 第 n−1、第 0 个人
            for k, p in poly.items():
                dist[k + add] = dist.get(k + add, F(0)) + p
    N = 2 ** n
    return {k: v / N for k, v in sorted(dist.items())}
