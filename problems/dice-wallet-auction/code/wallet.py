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


# ---------- 拓展 ----------

def best_vs_naive(d):
    """拓展 1：对手天真地出到 e + 3.5。你一旦赢，付 e + 3.5、得 d + e，赚 d − 3.5，和 e 无关。
    所以 d ≥ 4 时一直跟（退出价取 100），d ≤ 3 时马上退出（退出价 0）。"""
    return F(100) if d >= 4 else F(0)


def clock3(dice, rules):
    """拓展 2：三个人的公开加价拍卖。dice：三人的点数；rules[i](d, S, k)：玩家 i 的退出价，
    S = 已退出者点数之和（退出价公开，所以点数也公开），k = 还在场的人数。
    价格从 0 往上走；同一价格上同时退出的人一起退出，若会让场上没人，就在他们里面均分赢的机会。
    返回三人的收益（分数，平局取平均）。"""
    alive, S = [0, 1, 2], 0
    while True:
        k = len(alive)
        t = {i: F(rules[i](dice[i], S, k)) for i in alive}
        p = min(t.values())
        out = [i for i in alive if t[i] == p]
        if len(out) == k:                       # 全部同时退出：在他们里面随机挑一个赢，付 p
            v = sum(dice)
            return [F(v - p, k) if i in alive else F(0) for i in range(3)]
        alive = [i for i in alive if i not in out]
        S += sum(dice[i] for i in out)
        if len(alive) == 1:
            w = alive[0]
            return [F(sum(dice) - p) if i == w else F(0) for i in range(3)]


def eq3(d, S, k):
    """三人版的对称均衡：假设还在场的人都和我一样大，奖品值 S + k·d，出到这里。"""
    return S + k * d


def three_player_payoff():
    """三人都用 eq3 时每人的期望收益（216 种情况平均）。"""
    tot = [F(0)] * 3
    for a in DICE:
        for b in DICE:
            for c in DICE:
                u = clock3((a, b, c), [eq3] * 3)
                tot = [x + y for x, y in zip(tot, u)]
    return [x / 216 for x in tot]


def three_player_ex_post(grid=None):
    """检查三人版是事后均衡：对每种点数组合、每个玩家，把他的两段退出价（三人在场时 a、两人在场时 b）
    换成网格上的任意数，收益都不超过照 eq3 出价。返回最大的“改了以后多赚多少”（应为 0）。"""
    grid = grid or [F(k, 2) for k in range(0, 41)]
    worst = F(0)
    for dice in [(a, b, c) for a in DICE for b in DICE for c in DICE]:
        base = clock3(dice, [eq3] * 3)
        for i in range(3):
            for a in grid:
                for b in grid:
                    dev = (lambda a, b: (lambda d, S, k: a if k == 3 else b))(a, b)
                    rules = [eq3] * 3
                    rules[i] = dev
                    worst = max(worst, clock3(dice, rules)[i] - base[i])
    return worst
