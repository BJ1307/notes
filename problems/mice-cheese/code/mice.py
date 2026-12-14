"""老鼠和奶酪（第 139 题）。你 m 只老鼠、N − m 块奶酪；对手 m′ 只老鼠、N − m′ 块奶酪。
每轮对手先吃掉你 m′ 块奶酪；你的奶酪没吃完，你再吃掉对手 m 块。奶酪先吃完的一方输。"""
import numpy as np


def ceil_div(a, b):
    return -(-a // b)


def win(N, m, mp):
    """你是否赢：对手要 A = ⌈(N − m)/m′⌉ 轮吃完你，你要 B = ⌈(N − m′)/m⌉ 轮吃完他；
    对手每轮先动，所以你赢当且仅当 B < A。m = 0（没老鼠）或 m = N（没奶酪）一定输。"""
    if m <= 0 or m >= N:
        return False
    A = ceil_div(N - m, mp)
    B = ceil_div(N - mp, m)
    return B < A


def play(N, m, mp):
    """一轮一轮模拟，返回 (你是否赢, 每轮结束后双方剩下的奶酪)。用来核对公式。"""
    mine, theirs = N - m, N - mp
    log = []
    if mine <= 0:
        return False, log
    while True:
        mine -= mp                                       # 对手先吃
        if mine <= 0:
            log.append((max(mine, 0), theirs)); return False, log
        theirs -= m                                      # 你再吃
        log.append((mine, max(theirs, 0)))
        if theirs <= 0:
            return True, log


def win_counts(N, opp=None):
    """每个 m 能赢几个对手的选择（对手在 opp 里均匀随机，默认 1 到 N − 1）。"""
    opp = list(opp or range(1, N))
    return {m: sum(win(N, m, mp) for mp in opp) for m in range(0, N + 1)}, len(opp)


def best(N, opp=None):
    counts, n = win_counts(N, opp)
    top = max(counts.values())
    return [m for m in counts if counts[m] == top], top, n


def limit_measure(x, grid=200000):
    """N 很大时：老鼠占比 x，对手占比 y 在 (0, 1) 上均匀；你赢当且仅当 y·⌈(1 − y)/x⌉ < 1 − x。返回赢的比例。"""
    y = (np.arange(grid) + 0.5) / grid
    B = np.ceil((1 - y) / x)
    return float(np.mean(y * B < 1 - x))


def zero_sum_value(N):
    """追问之外：对手也聪明（同时选，零和）时你的最大胜率，用线性规划解混合策略。"""
    from scipy.optimize import linprog
    ms, mps = list(range(1, N)), list(range(1, N))
    M = np.array([[1.0 if win(N, m, mp) else 0.0 for mp in mps] for m in ms])
    n = len(ms)
    # 变量 (p_1..p_n, v)：最大化 v，s.t. 对每个对手选择 Σ p_m M[m, mp] ≥ v
    c = np.zeros(n + 1); c[-1] = -1
    A = np.hstack([-M.T, np.ones((len(mps), 1))])
    r = linprog(c, A_ub=A, b_ub=np.zeros(len(mps)), A_eq=np.hstack([np.ones((1, n)), [[0]]]), b_eq=[1],
                bounds=[(0, None)] * n + [(None, None)], method="highs")
    return -r.fun, {ms[i]: r.x[i] for i in range(n) if r.x[i] > 1e-9}


# ---------- 拓展 ----------

def win_first(N, m, mp):
    """拓展 1：你先动。你吃完对手要 B 轮，其间对手只吃了 B − 1 次：赢当且仅当 (B − 1)·m′ < N − m。"""
    if m <= 0 or m >= N:
        return False
    B = ceil_div(N - mp, m)
    return (B - 1) * mp < N - m


def first_mover_min_sure(N):
    """你先动时，能赢下对手所有选择（1 到 N − 1）的最少老鼠数。"""
    return min(m for m in range(1, N) if all(win_first(N, m, mp) for mp in range(1, N)))


def peak(b):
    """拓展 2：老鼠比例在 [1/(b+1), 1/b] 这一段时，胜率的峰值位置 x* = b/(b² + b − 1) 和峰值 (b² − 1)/(b(b² + b − 1))。"""
    from fractions import Fraction as F
    return F(b, b * b + b - 1), F(b * b - 1, b * (b * b + b - 1))
