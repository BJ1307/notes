"""掷到平方数就出局的最优停止（第 138 题）。

主问题：每次掷骰前可以停，拿走累计点数；掷出 1 或 4（平方数）立刻出局、得 0，否则把点数加进累计。
追问：改成“累计点数变成平方数（1、4、9、16、25、……）就出局”，每次掷的点数 1 到 6 都先加进去再判断。"""
from fractions import Fraction as F
from math import isqrt

BUST = {1, 4}
SAFE = [2, 3, 5, 6]


def is_square(n):
    return n > 0 and isqrt(n) ** 2 == n


def one_step_gain(s):
    """主问题里“再掷一次就停”比“现在停”多的期望：(2+3+5+6)/6 − (2/6)s = (16 − 2s)/6。"""
    return F(16 - 2 * s, 6)


def main_dp(cap=60):
    """主问题的动态规划（精确分数）。累计很大时一定停，所以从 cap 往回算。返回 V（字典）和策略。"""
    V, act = {}, {}
    for s in range(cap + 6, -1, -1):
        if s > cap:
            V[s], act[s] = F(s), "停"
            continue
        roll = sum(V[s + r] for r in SAFE) / 6                   # 掷到 1、4 得 0，不用加
        if roll > s:
            V[s], act[s] = roll, "掷"
        elif roll == s:
            V[s], act[s] = F(s), "一样"
        else:
            V[s], act[s] = F(s), "停"
    return V, act


def main_distribution(stop_at=8):
    """主问题按“累计 ≥ stop_at 就停”玩，最后收益的分布（精确）：{收益: 概率}。"""
    alive = {0: F(1)}
    out = {}
    while alive:
        nxt = {}
        for s, p in alive.items():
            if s >= stop_at:
                out[s] = out.get(s, 0) + p
                continue
            out[0] = out.get(0, 0) + p * F(2, 6)               # 掷到 1 或 4
            for r in SAFE:
                nxt[s + r] = nxt.get(s + r, 0) + p / 6
        alive = nxt
    return out


def square_dp(cap=3000, smallest=1):
    """追问：累计变成平方数就出局。浮点动态规划；累计超过 cap 时直接停（cap 足够大时不影响前面的策略）。
    smallest=9 是另一份面经的读法：只有 9、16、25、…… 出局，1 和 4 安全。"""
    V = [0.0] * (cap + 7)
    act = [""] * (cap + 7)
    for s in range(cap + 6, -1, -1):
        if s > cap:
            V[s], act[s] = float(s), "停"
            continue
        roll = sum(0.0 if is_square(s + r) and s + r >= smallest else V[s + r] for r in range(1, 7)) / 6
        if roll > s + 1e-12:
            V[s], act[s] = roll, "掷"
        else:
            V[s], act[s] = float(s), "停"
    return V, act


def stop_blocks(act, upto=130):
    """把追问里“停”的累计点数合并成连续的段。"""
    blocks, cur = [], None
    for s in range(upto + 1):
        if act[s] == "停":
            cur = [s, s] if cur is None else [cur[0], s]
        elif cur is not None:
            blocks.append(tuple(cur)); cur = None
    if cur is not None:
        blocks.append(tuple(cur))
    return blocks


def one_step_square(s):
    """追问里只看一步的差值：Σ_{s+r 不是平方数} (s + r)/6 − s。"""
    return sum(0 if is_square(s + r) else s + r for r in range(1, 7)) / 6 - s


def policy_value(policy, cap=3000):
    """追问里按给定策略（policy(s) 为 True 表示掷）玩的期望收益。"""
    V = [0.0] * (cap + 7)
    for s in range(cap + 6, -1, -1):
        if s > cap or not policy(s):
            V[s] = float(s)
        else:
            V[s] = sum(0.0 if is_square(s + r) else V[s + r] for r in range(1, 7)) / 6
    return V[0]


def hit_prob(d):
    """从距离 d（1 到 6）开始一直掷，正好踩到这个数的概率：h(d) = (1/6)Σ h(d − r)，h(0) = 1。"""
    h = [1.0]
    for k in range(1, d + 1):
        h.append(sum(h[k - r] for r in range(1, 7) if k - r >= 0) / 6)
    return h[d]


def square_distribution(act, cap=3000):
    """追问按策略 act 玩：出局的概率，以及停在每个累计上的概率。"""
    alive = {0: 1.0}
    bust, stop = 0.0, {}
    while alive:
        nxt = {}
        for s, p in alive.items():
            if act[s] == "停" or s > cap:
                stop[s] = stop.get(s, 0) + p
                continue
            for r in range(1, 7):
                if is_square(s + r):
                    bust += p / 6
                else:
                    nxt[s + r] = nxt.get(s + r, 0) + p / 6
        alive = nxt
    return bust, stop
