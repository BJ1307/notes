"""1 到 100 选数、大的减 10 再比（第 156 题）。两人各选一个 1 到 100 的整数。
如果 a > b，就比较 a − 10 和 b，大的赢；相等算平局（rule="tie"）。两人选一样的数也是平局。
等价说法：大的数要比小的大 10 以上才赢；大得不到 10，小的赢；正好大 10，平局。
纸笔结论：81 到 100 这 20 个数排成一个圈，每个数赢它“顺时针后面 9 个”、输给“前面 9 个”、和正对面平局；
所以在圈上对称地出（例如 90 和 100 各一半，或 81 到 100 均匀）就保证不输。代码只用来核对。"""
from fractions import Fraction as F

N, D = 100, 10


def payoff(a, b, rule="tie", d=D):
    """a 对 b 的结果：+1 赢、−1 输、0 平。rule 决定“正好大 d”时怎么算：tie 平局，small 小的赢，large 大的赢。"""
    if a == b:
        return 0
    if a < b:
        return -payoff(b, a, rule, d)
    x = a - d
    if x > b:
        return 1
    if x < b:
        return -1
    return {"tie": 0, "small": -1, "large": 1}[rule]


def against(p, b, rule="tie"):
    """混合策略 p（字典 数 → 概率）对纯策略 b 的期望。"""
    return sum(F(w) * payoff(a, b, rule) for a, w in p.items())


def worst(p, rule="tie"):
    """对手针对 p 时你的最坏期望，以及让你最坏的那些 b。"""
    vals = {b: against(p, b, rule) for b in range(1, N + 1)}
    m = min(vals.values())
    return m, [b for b, v in vals.items() if v == m]


def pair(k):
    """k 和 k + 10 各一半。"""
    return {k: F(1, 2), k + 10: F(1, 2)}


def uniform(lo, hi):
    return {a: F(1, hi - lo + 1) for a in range(lo, hi + 1)}


def circle_relation(a, b, lo=81, size=20):
    """把 lo..lo+size−1 看成一个圈，(b − a) mod size 落在 1..9 时 a 赢。用来验证“圈”的说法。"""
    s = (b - a) % size
    if s == 0 or s == size // 2:
        return 0
    return 1 if s < size // 2 else -1


def lp_value(rule="tie"):
    """用线性规划求博弈的价值和一个最优策略（辅助）。"""
    import numpy as np
    from scipy.optimize import linprog
    A = np.array([[payoff(a, b, rule) for b in range(1, N + 1)] for a in range(1, N + 1)], float)
    c = np.zeros(N + 1); c[-1] = -1
    Aub = np.hstack([-A.T, np.ones((N, 1))])
    Aeq = np.hstack([np.ones((1, N)), [[0]]])
    r = linprog(c, A_ub=Aub, b_ub=np.zeros(N), A_eq=Aeq, b_eq=[1],
                bounds=[(0, None)] * N + [(None, None)], method="highs")
    p = {a + 1: r.x[a] for a in range(N) if r.x[a] > 1e-9}
    return r.x[-1], p


# ---------- 第 3 问：全部最优策略 ----------

def _lp_matrix(rule="tie", d=D, n=N):
    import numpy as np
    return np.array([[payoff(a, b, rule, d) for b in range(1, n + 1)] for a in range(1, n + 1)], float)


def lp_extreme(weights, rule="tie", d=D, n=N):
    """在所有最优策略（对每个 b 期望都 ≥ 0）里，把 Σ weights[a]·p_a 推到最大。返回最大值。
    用来证明“p_k = p_{k+10}”和“80 以下概率为 0”：推到最大也只有 0。"""
    import numpy as np
    from scipy.optimize import linprog
    A = _lp_matrix(rule, d, n)
    c = np.zeros(n)
    for a, w in weights.items():
        c[a - 1] = -w
    r = linprog(c, A_ub=-A.T, b_ub=np.zeros(n), A_eq=np.ones((1, n)), b_eq=[1],
                bounds=[(0, None)] * n, method="highs")
    return -r.fun


def opposite_equal_ok(p, rule="tie"):
    """p 只放在 81..100、且 p_k = p_{k+10} 时，最坏期望是否为 0。"""
    return worst(p, rule)[0] == 0


# ---------- 拓展 ----------

def worst_general(p, rule="tie", d=D, n=N):
    vals = {b: sum(F(w) * payoff(a, b, rule, d) for a, w in p.items()) for b in range(1, n + 1)}
    return min(vals.values())


def pair_range(d, n=N):
    """拓展 2：{k, k + d} 各一半保证不输的 k 的范围（手算结论 max(1, n − 2d + 1) ≤ k ≤ n − d）。"""
    return [k for k in range(1, n - d + 1)
            if worst_general({k: F(1, 2), k + d: F(1, 2)}, "tie", d, n) == 0]


def three_cycle(lo=80, step=7):
    """拓展 1：“小的赢”规则下的三点石头剪刀布 {lo, lo + step, lo + 2·step} 各 1/3。"""
    return {lo: F(1, 3), lo + step: F(1, 3), lo + 2 * step: F(1, 3)}


def vs_naive(a, n=N, rule="tie"):
    """拓展 3：对手在 1..n 均匀乱选时，你出 a 的期望。"""
    return sum(F(payoff(a, b, rule), n) for b in range(1, n + 1))
