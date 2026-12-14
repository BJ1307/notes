"""两个孩子的家庭：53% 一男一女，47% 同性别，男男和女女各占一半。只用来核对页面里的手算。"""
from fractions import Fraction as F


def table(mixed=F(53, 100)):
    same = 1 - mixed
    return {"BB": same / 2, "GG": same / 2, "BG": mixed / 2, "GB": mixed / 2}


def p_second_boy_given_first_boy(mixed=F(53, 100)):
    t = table(mixed)
    return t["BB"] / (t["BB"] + t["BG"])


def fair_odds(p):
    """押“男孩”的公平赔率（赢时每押 1 赚多少）以及小数赔率。"""
    return (1 - p) / p, 1 / p


def correlation(mixed=F(53, 100)):
    """两个孩子性别（男 = 1）的相关系数。"""
    t = table(mixed)
    e1 = t["BB"] + t["BG"]
    e12 = t["BB"]
    return (e12 - e1 * e1) / (e1 * (1 - e1))


def range_without_order_assumption(mixed=F(53, 100), steps=53):
    """不假设两种出生顺序一样多：男女占 x（0 到 mixed），老大男时老二男的概率 = BB/(BB + x)。返回 (最小, 最大)。"""
    bb = (1 - mixed) / 2
    vals = [bb / (bb + mixed * F(i, steps)) for i in range(steps + 1)]
    return min(vals), max(vals)
