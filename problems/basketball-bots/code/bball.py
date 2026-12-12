"""投球比赛：六个目标（分数, 命中率），每人投 N 次，交替进行，总分高者赢。

对手一：每次都投 10 分（必中）。对手二：在第一次命中 100 分之前一直投 100 分，命中以后一直投 10 分。
后手：每一轮对手先投，你看到结果再选目标。先手：你先投，对手再投。
平局规则：tie = 平局算你赢的概率（0 = 算输，0.5 = 各一半，1 = 算赢）。
动态规划：状态 = (第几轮, 你领先多少分, 对手是否已经命中过 100)，值 = 最终获胜的概率。分数都是 10 的倍数。
"""
import numpy as np

TARGETS = [(10, 1.00), (20, 0.45), (30, 0.28), (40, 0.20), (50, 0.15), (100, 0.06)]


def opp_moves(opp, flag):
    """对手这一投的 (得分, 概率, 投完以后的 flag)。"""
    if opp == "ten" or (opp == "hundred" and flag):
        return [(10, 1.0, flag)]
    if opp == "hundred":
        return [(100, 0.06, 1), (0, 0.94, 0)]
    raise ValueError(opp)


def solve(N=10, opp="ten", tie=0.0, first=False):
    """返回 (V, policy)。V[r][f][i]：第 r 轮开始时（双方都投了 r 次）、对手 flag = f、你领先 L = (i − off)·10 分时的获胜概率。
    policy[r][f][i]：后手时是一个字典 {对手这一投的得分: 你的目标下标}；先手时是一个目标下标。"""
    off = 10 * N + 10                       # 领先的范围 −100N..100N（单位 10 分），留一点余量
    size = 2 * off + 1
    L = np.arange(size) - off
    V = np.zeros((N + 1, 2, size))
    term = np.where(L > 0, 1.0, np.where(L == 0, tie, 0.0))
    V[N, 0] = V[N, 1] = term
    pol = [[[None] * size for _ in range(2)] for _ in range(N)]
    clip = lambda i: np.clip(i, 0, size - 1)
    for r in range(N - 1, -1, -1):
        for f in (0, 1):
            nxt = V[r + 1]
            if not first:
                tot = np.zeros(size)
                choice = [dict() for _ in range(size)]
                for o, po, f2 in opp_moves(opp, f):
                    base = L - o // 10
                    vals = []
                    for s, p in TARGETS:
                        vals.append(p * nxt[f2][clip(base + s // 10 + off)] + (1 - p) * nxt[f2][clip(base + off)])
                    vals = np.array(vals)
                    best = vals.argmax(0)
                    tot += po * vals.max(0)
                    for i in range(size):
                        choice[i][o] = int(best[i])
                V[r, f] = tot
                for i in range(size):
                    pol[r][f][i] = choice[i]
            else:
                vals = []
                for s, p in TARGETS:
                    v = np.zeros(size)
                    for o, po, f2 in opp_moves(opp, f):
                        v += po * (p * nxt[f2][clip(L + (s - o) // 10 + off)] + (1 - p) * nxt[f2][clip(L - o // 10 + off)])
                    vals.append(v)
                vals = np.array(vals)
                V[r, f] = vals.max(0)
                best = vals.argmax(0)
                for i in range(size):
                    pol[r][f][i] = int(best[i])
    return V, pol, off


def win_prob(N=10, opp="ten", tie=0.0, first=False):
    V, _, off = solve(N, opp, tie, first)
    return float(V[0, 0, off])


def last_throw(deficit, tie=0.0):
    """最后一投（后手，已经看到对手的最终得分），落后 deficit 分：每个目标的获胜概率。"""
    out = []
    for s, p in TARGETS:
        if s > deficit:
            w = p
        elif s == deficit:
            w = p * tie
        else:
            w = 0.0
        if deficit < 0:
            w = 1.0 if s > 0 else 1.0                         # 已经领先：怎么投都赢
        out.append((s, p, w))
    return out


def candidate_vs_ten(N=10, tie=0.0):
    """对手一，面经里的候选策略：第一投 20；没中就依次 30、40、50；一旦命中就一直投 10；四次都没中以后按动态规划最优继续。
    返回获胜概率，以及“前 k 投之内领先”的概率。"""
    V, pol, off = solve(N, "ten", tie, False)
    ladder = [20, 30, 40, 50]
    p_of = dict(TARGETS)
    # 前四投里第一次命中就领先 10 分（20 − 10、30 − 20…），之后一直投 10 保持领先
    lead_by, miss = [], 1.0
    win = 0.0
    for k, s in enumerate(ladder):
        if k >= N:
            break
        p = p_of[s]
        win += miss * p                                       # 命中：领先 10，之后一直投 10，必赢（N 足够）
        miss *= 1 - p
        lead_by.append(1 - miss)
    if N > 4:
        # 四次都没中：落后 40 分，从第 5 轮开始按最优
        win += miss * V[4, 0, off - 4]
    return win, lead_by


def fixed_policy(N=10, opp="ten", tie=0.0, target=10):
    """每次都投同一个目标时的获胜概率（对比用）。"""
    off = 10 * N + 10
    size = 2 * off + 1
    L = np.arange(size) - off
    V = np.zeros((2, size))
    V[0] = V[1] = np.where(L > 0, 1.0, np.where(L == 0, tie, 0.0))
    s, p = target, dict(TARGETS)[target]
    clip = lambda i: np.clip(i, 0, size - 1)
    for r in range(N - 1, -1, -1):
        W = np.zeros_like(V)
        for f in (0, 1):
            for o, po, f2 in opp_moves(opp, f):
                base = L - o // 10
                W[f] += po * (p * V[f2][clip(base + s // 10 + off)] + (1 - p) * V[f2][clip(base + off)])
        V = W
    return float(V[0, off])


def policy_table(N=10, opp="ten", tie=0.0, o=10, flag=0, leads=range(-60, 30, 10)):
    """后手时，第 r 轮对手投出 o 以后，你在“投之前的分差”下选的目标（分差 = 你 − 对手，已经算上对手这一投）。"""
    V, pol, off = solve(N, opp, tie, False)
    T = [s for s, _ in TARGETS]
    rows = []
    for r in range(N):
        row = []
        for d in leads:
            i = off + (d + o) // 10                      # 对手投之前的领先 = 投之后的分差 + o
            if 0 <= i < len(pol[r][flag]) and o in pol[r][flag][i]:
                row.append(T[pol[r][flag][i][o]])
            else:
                row.append(None)
        rows.append(row)
    return rows
