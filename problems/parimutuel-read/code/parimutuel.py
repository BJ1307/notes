"""第 101 题：奖池（parimutuel）市场怎么读、押哪边。

记号：A 池里已有别人的钱 a，B 池里已有 b，总池 T = a + b；A 的真实胜率 p；抽水后留给赢家的比例 Q（不抽水 Q = 1）。
传 Fraction 进来，结果就是精确分数。
"""
from fractions import Fraction as Fr


def back_per_dollar(a, b, Q=1):
    """押 A 的每 1 美元，A 赢时拿回多少（含本金）：整个池子按出资比例分给押 A 的人。"""
    return Fr(Q) * (a + b) / a


def implied(a, b, Q=1):
    """市场隐含的 A 胜率 = 拿回倍数的倒数 = A 池占总池的比例（不抽水时）。"""
    return 1 / back_per_dollar(a, b, Q)


def small_bet_edge(a, b, p, Q=1):
    """押极小一笔在 A 上，每 1 美元的期望净收益：p × 拿回倍数 − 1 = p/q − 1。"""
    return p * back_per_dollar(a, b, Q) - 1


def bet_outcomes(x, a, b, p, Q=1):
    """押 x 在 A 上（自己的钱也进池子）：(A 赢时拿回, A 赢时净赚, A 输时净赚, 期望净收益)。"""
    back = Fr(Q) * (a + b + x) * x / (a + x)
    win, lose = back - x, -x
    return back, win, lose, p * win + (1 - p) * lose


def side_to_bet(a, b, p, Q=1):
    """一般规则：p > a/(Q·T) 押 A；1 − p > b/(Q·T) 押 B；都不满足就不押（抽水时可能出现）。"""
    if small_bet_edge(a, b, p, Q) > 0:
        return "A"
    if small_bet_edge(b, a, 1 - p, Q) > 0:
        return "B"
    return "不押"


def add_to_reach(a, b, target):
    """只往 A 加钱 y，让隐含胜率 (a + y)/(a + b + y) 变成 target。"""
    return (target * (a + b) - a) / (1 - target)


def zero_ev_bet(a, b, p):
    """押 A 的期望净收益刚好为 0 的金额（大于 0 时）：p·b/(a + x) = 1 − p。"""
    return p * b / (1 - p) - a
