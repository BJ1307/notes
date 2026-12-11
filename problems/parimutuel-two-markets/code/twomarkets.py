"""第 104 题：同一场比赛、两个奖池，不知道真实胜率，怎么套利、每边押多少。

市场 1：A 池 3、B 池 7；市场 2：A 池 6、B 池 4（都是别人的钱，不抽水）。
你在市场 1 押 A 共 x，在市场 2 押 B 共 y。传 Fraction 进来，结果就是精确分数。
"""
from math import sqrt

M1, M2 = (3, 7), (6, 4)


def net_win(stake, own, other):
    """在某个池子押 stake，押中时的净赚：分走对面池子 other 的 stake/(own + stake)。"""
    return stake * other / (own + stake)


def profits(x, y, m1=M1, m2=M2):
    """(A 赢时的总净收益, B 赢时的总净收益)。A 赢：市场 1 赢、市场 2 输 y；B 赢：市场 2 赢、市场 1 输 x。"""
    (a1, b1), (a2, b2) = m1, m2
    return net_win(x, a1, b1) - y, net_win(y, b2, a2) - x


def arbitrage_exists(m1=M1, m2=M2):
    """押一点点就能两头赚 ⟺ A 在市场 1 的价格低于在市场 2 的价格：a1/(a1+b1) < a2/(a2+b2)。"""
    (a1, b1), (a2, b2) = m1, m2
    return a1 * (a2 + b2) < a2 * (a1 + b1)


def marginal_price(stake, own, other):
    """在某个池子已经押了 stake 后，再押一点点，买到“这一边赢就付 1 美元”的边际价格：1/(1 + own·other/(own+stake)²)。"""
    return 1 / (1 + own * other / (own + stake) ** 2)


def maxmin(m1=M1, m2=M2):
    """最大化两种结局里较差的那个净收益。

    最优点满足两个条件：两种结局一样好；两个市场的边际价格加起来等于 1，
    即 (a1 + x)(b2 + y) = √(a1·b1·b2·a2)。沿第二条曲线二分第一条。返回 (x, y, 保底收益, p̂)。
    """
    (a1, b1), (a2, b2) = m1, m2
    k = sqrt(a1 * b1 * b2 * a2)
    y_of = lambda x: k / (a1 + x) - b2          # noqa: E731
    lo, hi = 0.0, k / b2 - a1                    # 在 hi 处 y = 0
    for _ in range(200):
        x = (lo + hi) / 2
        pa, pb = profits(x, y_of(x), m1, m2)
        if pa < pb:                              # A 赢时太少：多押市场 1
            lo = x
        else:
            hi = x
    x = (lo + hi) / 2
    y = y_of(x)
    return x, y, min(profits(x, y, m1, m2)), marginal_price(x, a1, b1)


def isaacs(p, stake_side_pool, other_pool):
    """知道真实胜率 p 时，单个市场里押胜率为 p 的那一边的最优金额（第 103 题的公式）。"""
    return max(sqrt(p * stake_side_pool * other_pool / (1 - p)) - stake_side_pool, 0.0)
