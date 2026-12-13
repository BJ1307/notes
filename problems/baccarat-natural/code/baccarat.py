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
