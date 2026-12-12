"""两颗骰子的公开加价拍卖（第 137 题，“钱包游戏”的骰子版）。

每人只看到自己的骰子 d1 或 d2，奖品值 d1 + d2。价格从 0 往上加，每人心里有一个“退出价”；
价格先到谁的退出价谁就退出，另一个人赢，付的是退出者最后的价格（加价可以任意小）。
两人退出价相同时各一半概率赢（赢家付这个价）。策略 = 骰子点数 → 退出价。"""
from fractions import Fraction as F

DICE = range(1, 7)


def payoffs(s1, s2):
    """两人的期望收益。s1、s2：函数，骰子点数 → 退出价。"""
    u1 = u2 = F(0)
    for d1 in DICE:
        for d2 in DICE:
            t1, t2, v = F(s1(d1)), F(s2(d2)), d1 + d2
            if t1 > t2:
                u1 += v - t2
            elif t2 > t1:
                u2 += v - t1
            else:
                u1 += F(1, 2) * (v - t1)
                u2 += F(1, 2) * (v - t1)
    return u1 / 36, u2 / 36


def my_payoff(d1, t, s2):
    """我是玩家 1、骰子 d1、退出价 t，对手按 s2 出价时，我的期望收益（对 d2 平均）。"""
    u = F(0)
    for d2 in DICE:
        t2, v = F(s2(d2)), d1 + d2
        if t > t2:
            u += v - t2
        elif t == t2:
            u += F(1, 2) * (v - t)
    return u / 6


def best_interval(d1, s2, grid=None):
    """对手按 s2 出价时，我的所有最优退出价（在网格上）。"""
    grid = grid or [F(k, 4) for k in range(0, 61)]
    vals = {t: my_payoff(d1, t, s2) for t in grid}
    m = max(vals.values())
    return m, [t for t in grid if vals[t] == m]


def symmetric(d):
    """对称均衡：退出价 = 2 × 自己的点数（假设对手和自己点数一样时，奖品值 2d）。"""
    return 2 * d


def naive(d):
    """天真的出价：退出价 = 自己的点数 + 对手点数的平均 3.5，会遭遇赢家诅咒。"""
    return F(d) + F(7, 2)


def asymmetric(lam):
    """不对称均衡族：玩家 1 退出价 λ·d1，玩家 2 退出价 λ/(λ − 1)·d2（λ > 1）。"""
    lam = F(lam)
    return (lambda d: lam * d), (lambda d: lam / (lam - 1) * d)


def is_equilibrium(s1, s2):
    """检查 s1、s2 互为最优反应（每个点数上的退出价都在最优集合里）。"""
    for d in DICE:
        m1, ts1 = best_interval(d, s2)
        if my_payoff(d, F(s1(d)), s2) != m1:
            return False
        m2, ts2 = best_interval(d, s1)
        if my_payoff(d, F(s2(d)), s1) != m2:
            return False
    return True
