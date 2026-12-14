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


def simulate_bet(x, a, b, p, n=1_000_000, seed=0):
    """直接按规则模拟 n 场：每场先定谁赢，再把整个池子按出资比例分给赢的一边，算押 x 在 A 上的平均净收益。
    不用任何化简过的公式，用来核对 bet_outcomes。"""
    import numpy as np
    rng = np.random.default_rng(seed)
    a_wins = rng.random(n) < float(p)
    pool, mine_a, side_a = a + b + x, x, a + x
    payout = np.where(a_wins, pool * mine_a / side_a, 0.0)
    return float((payout - x).mean()), float((payout - x).std() / np.sqrt(n))


def brute_rule_agreement(amax=7, steps=50, xmax=60):
    """对 a, b = 1..amax、p = 0.1..0.9，暴力枚举押 A 或押 B 的金额 x = 1/steps, 2/steps, …，
    看"有没有某个金额期望为正"是否和一般规则一致。返回 (组合数, 一致的组合数)。"""
    import itertools
    n = ok = 0
    for a, b in itertools.product(range(1, amax + 1), repeat=2):
        for k in range(1, 10):
            p = Fr(k, 10)
            ea = max(bet_outcomes(Fr(x, steps), a, b, p)[3] for x in range(1, xmax))
            eb = max(bet_outcomes(Fr(x, steps), b, a, 1 - p)[3] for x in range(1, xmax))
            brute = "A" if ea > 0 else ("B" if eb > 0 else "不押")
            n += 1; ok += brute == side_to_bet(a, b, p)
    return n, ok
