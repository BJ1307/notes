"""带硬币的石头剪刀布（第 151 题）。裁判抛公平硬币，只告诉对手：正面（概率 h）对手必须出石头，反面随便出。
你随便出。输的人付赢的人 100，平局不给钱。你最多愿意付多少钱玩？= 这个零和博弈对你的价值。
动作顺序：0 石头、1 布、2 剪刀。"""
from fractions import Fraction as F

A = [[0, -1, 1],          # 你出石头：对石头平、对布输、对剪刀赢
     [1, 0, -1],          # 你出布
     [-1, 1, 0]]          # 你出剪刀


def payoff(p, q, h=F(1, 2)):
    """你按 p 出、对手反面时按 q 出，你的期望（以 1 为单位，乘 100 就是美元）。"""
    m = [h * (j == 0) + (1 - h) * q[j] for j in range(3)]     # 对手实际出的分布
    return sum(p[i] * m[j] * A[i][j] for i in range(3) for j in range(3))


def value_lp(h=0.5):
    """线性规划：你最大化 v，约束是对手反面出任何一种纯策略时你的期望都 ≥ v。"""
    import numpy as np
    from scipy.optimize import linprog
    cols = [[h * A[i][0] + (1 - h) * A[i][j] for i in range(3)] for j in range(3)]
    c = [0, 0, 0, -1]
    Aub = [[-x for x in col] + [1] for col in cols]
    r = linprog(c, A_ub=Aub, b_ub=[0, 0, 0], A_eq=[[1, 1, 1, 0]], b_eq=[1], bounds=[(0, None)] * 3 + [(None, None)], method="highs")
    return -r.fun, list(r.x[:3])


def opponent_lp(h=0.5):
    """对手的线性规划：最小化 w，约束是你出任何一种纯策略时你的期望都 ≤ w。返回 (w, 反面时的 q)。"""
    from scipy.optimize import linprog
    rows = []
    for i in range(3):
        # 你出 i 时你的期望 = h·A[i][0] + (1 − h)·Σ_j q_j A[i][j]
        rows.append([(1 - h) * A[i][j] for j in range(3)] + [-1])
    b = [-h * A[i][0] for i in range(3)]
    r = linprog([0, 0, 0, 1], A_ub=rows, b_ub=b, A_eq=[[1, 1, 1, 0]], b_eq=[1], bounds=[(0, None)] * 3 + [(None, None)], method="highs")
    return r.fun, list(r.x[:3])


def exact_half():
    """h = 1/2 的精确解：你 (1/3, 2/3, 0)，对手反面 (0, 1/3, 2/3)，价值 1/6。"""
    p = [F(1, 3), F(2, 3), F(0)]
    q = [F(0), F(1, 3), F(2, 3)]
    return payoff(p, q), p, q


# ---------- 拓展 ----------

def value_formula(h):
    """拓展 1：正面概率 h 时的价值（手算的分段公式）。"""
    h = F(h)
    if h <= F(1, 3):
        return F(0)
    if h <= F(2, 3):
        return h - F(1, 3)
    return 2 * h - 1


def value_forced_set(h, allowed):
    """拓展 2：正面（概率 h）时对手只能从 allowed 里出（任意混合），反面随便出。
    对手选“实际出拳的分布” m = h·x + (1 − h)·y，最小化你的最好纯策略的期望 max_i (A m)_i。线性规划。"""
    from scipy.optimize import linprog
    allowed = list(allowed)
    k = len(allowed)
    # 变量：x（k 个）、y（3 个）、w
    n = k + 3 + 1
    A_ub, b_ub = [], []
    for i in range(3):
        row = [0.0] * n
        for t, j in enumerate(allowed):
            row[t] = h * A[i][j]
        for j in range(3):
            row[k + j] = (1 - h) * A[i][j]
        row[-1] = -1.0
        A_ub.append(row); b_ub.append(0.0)
    A_eq = [[1.0] * k + [0.0] * 4, [0.0] * k + [1.0] * 3 + [0.0]]
    r = linprog([0.0] * (n - 1) + [1.0], A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1, 1],
                bounds=[(0, None)] * (n - 1) + [(None, None)], method="highs")
    return r.fun


def value_no_scissors_formula(h):
    """正面时对手只是不能出剪刀（石头、布随便）：h ≤ 2/3 时 0，否则 h − 2/3。"""
    h = F(h)
    return F(0) if h <= F(2, 3) else h - F(2, 3)
