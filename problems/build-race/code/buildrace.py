"""第 228 题：盖楼、招人或拆楼（同时行动，你 25 层、对手 40 层，各 10 人）。

规则：每天两人同时选一项：盖楼（楼高 + 成员数）、招募（成员 + 5）、拆楼（对手楼高归 0）。
当天先结算盖楼，达到目标立刻获胜（两人同一天达到算平局）；再结算拆楼。
记分：你赢 +1、你输 −1、平局或到期限还没人赢 0。H 天的期限只用来让倒推能算完；H → ∞ 就是原题。

state = (day, h1, m1, h2, m2)：第 day 天开始时，你的楼高 h1、成员 m1，对手的楼高 h2、成员 m2。
成员数超过目标没用（一次就能盖完），所以封顶在目标。
"""
from functools import lru_cache
import numpy as np
from scipy.optimize import linprog

T1, T2, M0, ADD = 25, 40, 10, 5
ACT = ("B", "R", "D")   # 盖楼、招募、拆楼


def solve_matrix(A):
    """零和矩阵博弈：行玩家最大化。返回 (值, 行玩家的混合策略)。"""
    A = np.asarray(A, float)
    lo, hi = A.min(axis=1).max(), A.max(axis=0).min()
    if abs(lo - hi) < 1e-12:                       # 有纯策略鞍点
        x = np.zeros(len(A)); x[int(A.min(axis=1).argmax())] = 1
        return lo, x
    s = A - A.min() + 1                            # 平移成正数，标准 LP：min Σu，sᵀu ≥ 1
    res = linprog(np.ones(len(A)), A_ub=-s.T, b_ub=-np.ones(s.shape[1]), bounds=[(0, None)] * len(A), method="highs")
    x = res.x / res.x.sum()
    return 1 / res.x.sum() + A.min() - 1, x


def step(state, a, b, undo=False):
    """一天的结算。返回 ('end', 分数) 或 ('go', 下一个状态)。
    undo=True 是另一种读法：当天达到目标的楼也会被当天的拆楼拆掉（先拆后判胜负）。"""
    day, h1, m1, h2, m2 = state
    nh1 = h1 + m1 if a == "B" else h1
    nm1 = min(m1 + ADD, T1) if a == "R" else m1
    nh2 = h2 + m2 if b == "B" else h2
    nm2 = min(m2 + ADD, T2) if b == "R" else m2
    if undo:
        if a == "D": nh2 = 0
        if b == "D": nh1 = 0
    w1, w2 = nh1 >= T1, nh2 >= T2
    if w1 or w2:
        return "end", (w1 > w2) - (w2 > w1)       # 都达到：0
    if a == "D": nh2 = 0
    if b == "D": nh1 = 0
    return "go", (day + 1, nh1, nm1, nh2, nm2)


def make_solver(H, undo=False):
    @lru_cache(None)
    def V(state):
        if state[0] > H:
            return 0.0
        return solve_matrix(matrix(state))[0]

    def matrix(state):
        A = []
        for a in ACT:
            row = []
            for b in ACT:
                kind, x = step(state, a, b, undo)
                row.append(float(x) if kind == "end" else V(x))
            A.append(row)
        return A
    return V, matrix


def value(H, undo=False):
    V, _ = make_solver(H, undo)
    return V((1, 0, M0, 0, M0))


def policy(H, state):
    """在某个状态的 (矩阵, 值, 你的策略, 对手的策略)。"""
    V, matrix = make_solver(H)
    A = np.array(matrix(state))
    v, x = solve_matrix(A)
    _, y = solve_matrix(-A.T)
    return A, v, x, y


def x_value_closed(H, d):
    """X =（0, 15, 0, 15）在第 d 天的值，纸笔结果：1 − 1/(H − d)（d ≤ H − 1）。"""
    return 1 - 1 / (H - d)


def fastest(target, members=M0):
    """没人拆你时，最早第几天能盖到 target，以及所有最快的走法。"""
    best, ways = None, []
    def go(day, h, m, path):
        nonlocal best, ways
        if best is not None and day > best:
            return
        for a in "BR":
            nh, nm = (h + m, m) if a == "B" else (h, m + ADD)
            if nh >= target:
                if best is None or day < best:
                    best, ways = day, []
                ways.append(path + a)
            elif day < 8:
                go(day + 1, nh, nm, path + a)
    go(1, 0, members, "")
    return best, sorted(set(ways))


def guarantee(eps, t=None):
    """在 X 状态你每天以 ε 招募、1 − ε 盖楼。对手一直拆，到第 t 天改成招募（t=None 表示永远拆）。
    返回你赢的概率（无期限）。"""
    if t is None:
        return 1.0                                # 每天 ε 的机会招募 → 迟早招募 → 必胜
    return 1 - (1 - eps) ** (t - 1) * eps


def win_vs_stationary(eps, q):
    """你在 X 每天以 ε 招募；对手每天以 q 拆楼、1 − q 招募。你赢的概率（无期限）。
    每天：(盖, 拆) 继续；(盖, 招) 你赢；(招, 拆) 你赢（进入必胜状态）；(招, 招) 平局。"""
    stop = 1 - (1 - eps) * q
    return 1 - eps * (1 - q) / stop if stop > 0 else 0.0


def path_outcomes(H):
    """按 H 天的均衡策略从第 1 天往前推，返回 (赢, 平, 输) 的概率和第 2 天起“还停在 X”的概率。"""
    V, matrix = make_solver(H)
    frontier = {(1, 0, M0, 0, M0): 1.0}
    out = {1: 0.0, 0: 0.0, -1: 0.0}
    at_x = {}
    while frontier:
        new = {}
        for st, pr in frontier.items():
            if st[0] > H:
                out[0] += pr; continue
            if st[1:] == (0, 15, 0, 15):
                at_x[st[0]] = at_x.get(st[0], 0) + pr
            A = np.array(matrix(st)); _, x = solve_matrix(A); _, y = solve_matrix(-A.T)
            for i, a in enumerate(ACT):
                for j, b in enumerate(ACT):
                    q = pr * x[i] * y[j]
                    if q < 1e-15:
                        continue
                    kind, nxt = step(st, a, b)
                    if kind == "end":
                        out[nxt] += q
                    else:
                        new[nxt] = new.get(nxt, 0) + q
        frontier = new
    return out[1], out[0], out[-1], at_x
