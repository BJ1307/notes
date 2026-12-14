"""5 行 10 列的格子，每格以 0.1 的概率是黑的；“特殊线”每列选一个黑格、相邻两列行号差不超过 1。只用来核对页面里的手算。"""
from fractions import Fraction as F
import random


def count_lines(rows=5, cols=10):
    """行号序列 (r₁, …, r_cols) 的个数：每列的计数 = 上一列相邻三行之和。"""
    v = [1] * rows
    table = [v[:]]
    for _ in range(cols - 1):
        v = [sum(v[j] for j in (i - 1, i, i + 1) if 0 <= j < rows) for i in range(rows)]
        table.append(v[:])
    return sum(v), table


def expected_lines(p=F(1, 10), rows=5, cols=10):
    return count_lines(rows, cols)[0] * p ** cols


def simulate(p=0.1, rows=5, cols=10, trials=200000, seed=0):
    """数每张随机格子里有几条特殊线（每列的计数只沿黑格传递）。用 p 大一点也能核对公式。"""
    rng = random.Random(seed)
    tot = 0
    for _ in range(trials):
        black = [[rng.random() < p for _ in range(cols)] for _ in range(rows)]
        v = [1 if black[i][0] else 0 for i in range(rows)]
        for c in range(1, cols):
            v = [(sum(v[j] for j in (i - 1, i, i + 1) if 0 <= j < rows) if black[i][c] else 0) for i in range(rows)]
        tot += sum(v)
    return tot / trials


def p_at_least_one(p=F(1, 10), rows=5, cols=10):
    """至少有一条特殊线的精确概率。状态是“哪些行上有一条到这一列为止都合法的部分线”（行的子集），
    一列一列推：下一列能接上的行 = 当前集合的邻居里涂黑的那些。"""
    from itertools import product
    p = F(p)
    q = 1 - p
    pats = []
    for bits in product((0, 1), repeat=rows):
        pr = F(1)
        for b in bits:
            pr *= p if b else q
        pats.append((bits, pr))
    dist = {}
    for bits, pr in pats:
        s = frozenset(i for i in range(rows) if bits[i])
        dist[s] = dist.get(s, 0) + pr
    for _ in range(cols - 1):
        nd = {}
        for s, ps_ in dist.items():
            if not s:
                nd[s] = nd.get(s, 0) + ps_
                continue
            reach = {j for i in s for j in (i - 1, i, i + 1) if 0 <= j < rows}
            for bits, pr in pats:
                t = frozenset(i for i in reach if bits[i])
                nd[t] = nd.get(t, 0) + ps_ * pr
        dist = nd
    return 1 - dist.get(frozenset(), 0)


def growth_rate(rows=5):
    """三对角矩阵的最大特征值 1 + 2cos(π/(rows + 1))。"""
    from math import cos, pi
    return 1 + 2 * cos(pi / (rows + 1))


def second_moment(p=F(1, 10), rows=5, cols=10):
    """E[N²] = Σ 两条线（可以相同）都成真的概率 = Σ p^{两条线合起来用到的格子数}。
    对“两条线在这一列各在哪一行”做动态规划：同一行时这一列用 1 个格子（乘 p），不同行时 2 个（乘 p²）。"""
    p = F(p)
    w = lambda r, s: p if r == s else p * p
    v = {(r, s): w(r, s) for r in range(rows) for s in range(rows)}
    for _ in range(cols - 1):
        v = {(r, s): w(r, s) * sum(v.get((a, b), 0) for a in (r - 1, r, r + 1) for b in (s - 1, s, s + 1))
             for r in range(rows) for s in range(rows)}
    return sum(v.values())


def single_swap_neighbors(rows=5, cols=10):
    """平均每条可能的线，有多少条“只差一列”的可能的线。"""
    lines = []

    def dfs(seq):
        if len(seq) == cols:
            lines.append(seq)
            return
        for r in range(rows):
            if not seq or abs(r - seq[-1]) <= 1:
                dfs(seq + [r])
    dfs([])
    tot = 0
    for L in lines:
        for c in range(cols):
            for r in range(rows):
                if r != L[c] and (c == 0 or abs(r - L[c - 1]) <= 1) and (c == cols - 1 or abs(r - L[c + 1]) <= 1):
                    tot += 1
    return F(tot, len(lines))
