"""百家乐的两张牌点数（无限副牌近似）。只用来核对页面里的手算。

点数：A = 1，2–9 按面值，10/J/Q/K = 0；两张牌加起来只看个位。13 种牌面等可能。
"""
from fractions import Fraction as F
from itertools import product
import random

VALUES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 0, 0, 0]     # 13 种牌面的点数


def two_card_counts():
    """169 种（有序）牌面组合里，每个总点数 0..9 出现几次。"""
    c = [0] * 10
    for a, b in product(VALUES, VALUES):
        c[(a + b) % 10] += 1
    return c


def dist():
    return [F(x, 169) for x in two_card_counts()]


def natural():
    d = dist()
    return d[8] + d[9]


def tie_two_card(cond_no_natural=False):
    """只发两张牌（不补牌）时的平局概率；cond_no_natural：已知两人都没有天牌。"""
    d = dist()
    if cond_no_natural:
        s = sum(d[:8])
        return sum((x / s) ** 2 for x in d[:8])
    return sum(x * x for x in d)


def tie_ev(p, odds=8):
    """押平局 1 块：赢的概率 p，赢了净赚 odds。"""
    return odds * p - (1 - p)


def deck_natural(decks=8):
    """d 副牌不放回地发两张，天牌的精确概率（核对“无限副牌”的近似）。"""
    cnt = {v: 4 * decks * VALUES.count(v) for v in range(10)}
    tot = 52 * decks
    hit = 0
    for a in range(10):
        for b in range(10):
            if (a + b) % 10 >= 8:
                hit += cnt[a] * (cnt[b] - (1 if a == b else 0))
    return F(hit, tot * (tot - 1))


# ---- 第三张牌的变体（另一份面经）：0 到 5 点补一张，6、7 停，8、9 天牌 ----

def final_distribution(q=None):
    """单张牌点数的分布 q（默认标准牌：0 点 4/13，其余 1/13），返回 (两张的分布, 补牌规则后的最终分布)。"""
    q = q or ([F(4, 13)] + [F(1, 13)] * 9)
    T = [sum(q[a] * q[(t - a) % 10] for a in range(10)) for t in range(10)]
    P = [0 * q[0]] * 10
    for t in range(10):
        if t >= 6:
            P[t] += T[t]
        else:
            for c in range(10):
                P[(t + c) % 10] += T[t] * q[c]
    return T, P


def tie_final(q=None):
    """两人都按补牌规则：最终点数相同的概率。"""
    _, P = final_distribution(q)
    return sum(x * x for x in P)


# 两人用同一副（可以自己定比例的）牌时，平局概率最小的单张分布（数值优化的结果，见页面）
MIN_TIE_Q = [0.402048, 0.150919, 0.094921, 0.083760, 0.075725, 0.070469, 0.0, 0.035768, 0.040883, 0.045508]
