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
