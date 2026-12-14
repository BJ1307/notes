"""45 人锦标赛要不要报名（第 179 题）。5 轮，每轮最多 5 人比赛；上一轮的赢家占一个位置，其余位置从报名者里随机抽。
输的人淘汰，没上场的人留在池子里；第 5 轮的赢家赢得锦标赛。假设每一场里每个上场的人赢的机会相同。
关键：报名但没被抽中不吃亏（还留在池子里）；被抽中时赢得锦标赛的概率是 (1/k)·(之后每轮都赢的概率)。
所以“报名”当且仅当“被抽中时的胜率 ≥ 继续等的价值”。代码求对称均衡（每人以概率 v 报名），只用来核对。"""
from functools import lru_cache
from math import comb

ROUNDS, PLAYERS, SEATS = 5, 45, 5


def pmf(n, v):
    return [comb(n, x) * v ** x * (1 - v) ** (n - x) for x in range(n + 1)]


@lru_cache(maxsize=None)
def state(r, m, d):
    """第 r 轮开始，池子里还有 m 个没上过场的人，d = 1 表示有上一轮的赢家。
    返回 (v, W, D)：均衡报名概率、池子里一个人的胜率、卫冕者（上一轮赢家）的胜率。"""
    if r > ROUNDS:
        return 0.0, 0.0, 1.0
    s = SEATS - d                                      # 给报名者的位置

    def pay(v, me):
        if m == 0:
            return 0.0
        tot = 0.0
        for x, px in enumerate(pmf(m - 1, v)):
            V = x + me                                 # 报名的人数
            sel = min(V, s)
            k = sel + d                                # 这一轮上场人数
            nxt = state(r + 1, m - sel, 1 if k > 0 else 0)
            if me:
                p = sel / V
                tot += px * (p * nxt[2] / k + (1 - p) * nxt[1])
            else:
                tot += px * nxt[1]
        return tot

    def gain(v):
        return pay(v, 1) - pay(v, 0)

    if m == 0:
        v = 0.0
    elif gain(1.0) >= 0:
        v = 1.0
    elif gain(0.0) <= 0:
        v = 0.0
    else:                                              # 混合：报名和不报名一样好
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if gain(mid) > 0 else (lo, mid)
        v = lo
    W = (pay(v, 1) if v > 0 else pay(v, 0)) if m > 0 else 0.0
    D = 0.0
    if d:
        for x, px in enumerate(pmf(m, v) if m else [1.0]):
            sel = min(x, s)
            D += px * state(r + 1, m - sel, 1)[2] / (sel + 1)
    return v, W, D


def win_if_selected(r, players_this_round=SEATS, later_full=True):
    """被抽中参加第 r 轮、这一轮 k 人、之后每轮都是满的 5 人时，赢得锦标赛的概率 (1/k)(1/5)^{5−r}。"""
    return (1 / players_this_round) * (1 / SEATS) ** (ROUNDS - r)


def path():
    """按均衡往前推：每一轮报名人数的期望、这一轮实际上场人数的期望。"""
    dist = {(PLAYERS, 0): 1.0}
    out = []
    for r in range(1, ROUNDS + 1):
        new, exp_vol, exp_play = {}, 0.0, 0.0
        for (m, d), p in dist.items():
            v = state(r, m, d)[0]
            s = SEATS - d
            for x, px in enumerate(pmf(m, v)):
                sel = min(x, s)
                exp_vol += p * px * x
                exp_play += p * px * (sel + d)
                key = (m - sel, 1 if sel + d > 0 else 0)
                new[key] = new.get(key, 0.0) + p * px
        out.append((r, exp_vol, exp_play))
        dist = new
    return out


# ---------- 拓展 ----------

def path_n(n):
    """拓展 1：n 个人时按均衡往前推，返回每轮 (轮次, 报名概率（第一种状态）, 平均报名人数, 平均上场人数) 和每人胜率。"""
    dist = {(n, 0): 1.0}
    out = []
    for r in range(1, ROUNDS + 1):
        new, exp_vol, exp_play, vs = {}, 0.0, 0.0, []
        for (m, d), p in dist.items():
            v = state(r, m, d)[0]
            vs.append((p, v))
            s = SEATS - d
            for x, px in enumerate(pmf(m, v)):
                sel = min(x, s)
                exp_vol += p * px * x
                exp_play += p * px * (sel + d)
                key = (m - sel, 1 if sel + d > 0 else 0)
                new[key] = new.get(key, 0.0) + p * px
        main_v = max(vs)[1]
        out.append((r, main_v, exp_vol, exp_play))
        dist = new
    return out, state(1, n, 0)[1]


@lru_cache(maxsize=None)
def br_pool(r, mo, d, s):
    """拓展 2：你在池子里，另外还有 mo 个人在池子里，d 表示有（别人当）卫冕者。
    别人都按“人人一样强”的均衡做；你每场赢的概率是 s/(s + k − 1)（k 是这一场人数）。
    返回 (你的最优胜率, 你是否报名)。"""
    if r > ROUNDS:
        return 0.0, False
    v = state(r, mo + 1, d)[0]
    seats = SEATS - d
    vol = wait = 0.0
    for x, px in enumerate(pmf(mo, v)):
        V = x + 1
        p = min(1.0, seats / V)
        sel = min(V, seats)
        k = sel + d
        win = s / (s + k - 1)
        vol += px * p * win * br_def(r + 1, mo - (sel - 1), s)
        if p < 1:
            vol += px * (1 - p) * br_pool(r + 1, mo - seats, 1, s)[0]
        sel0 = min(x, seats)
        wait += px * br_pool(r + 1, mo - sel0, 1 if sel0 + d > 0 else 0, s)[0]
    return (vol, True) if vol > wait else (wait, False)


def br_both(r, mo, d, s):
    """同 br_pool，但返回 (报名的胜率, 不报名的胜率)。"""
    v = state(r, mo + 1, d)[0]
    seats = SEATS - d
    vol = wait = 0.0
    for x, px in enumerate(pmf(mo, v)):
        V = x + 1
        p = min(1.0, seats / V)
        sel = min(V, seats)
        win = s / (s + sel + d - 1)
        vol += px * p * win * br_def(r + 1, mo - (sel - 1), s)
        if p < 1:
            vol += px * (1 - p) * br_pool(r + 1, mo - seats, 1, s)[0]
        sel0 = min(x, seats)
        wait += px * br_pool(r + 1, mo - sel0, 1 if sel0 + d > 0 else 0, s)[0]
    return vol, wait


@lru_cache(maxsize=None)
def br_def(r, mo, s):
    """你是卫冕者，池子里还有 mo 个别人。"""
    if r > ROUNDS:
        return 1.0
    v = state(r, mo, 1)[0]
    tot = 0.0
    for x, px in enumerate(pmf(mo, v)):
        sel = min(x, SEATS - 1)
        k = sel + 1
        tot += px * s / (s + k - 1) * br_def(r + 1, mo - sel, s)
    return tot


