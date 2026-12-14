"""巧克力网格（第 149 题）：R 行 C 列，随机吃掉 k 块（每种 k 块组合等可能），剩下的部分分成几块。
两块巧克力相邻（上下左右共边）才连在一起。"""
from itertools import combinations
from math import comb
from fractions import Fraction as F


def pieces(R, C, eaten):
    """吃掉 eaten（集合）以后剩下几块：从每个没访问过的格子出发做一次搜索。"""
    seen, n = set(), 0
    for r in range(R):
        for c in range(C):
            if (r, c) in eaten or (r, c) in seen:
                continue
            n += 1
            stack = [(r, c)]
            seen.add((r, c))
            while stack:
                x, y = stack.pop()
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < R and 0 <= ny < C and (nx, ny) not in eaten and (nx, ny) not in seen:
                        seen.add((nx, ny))
                        stack.append((nx, ny))
    return n


def distribution(R, C, k):
    """所有 C(RC, k) 种吃法里，剩下块数的分布 {块数: 吃法数}。"""
    cells = [(r, c) for r in range(R) for c in range(C)]
    out = {}
    for e in combinations(cells, k):
        n = pieces(R, C, set(e))
        out[n] = out.get(n, 0) + 1
    return out, comb(R * C, k)


def count_2xn(n):
    """2 行 n 列吃 2 块：断开当且仅当吃掉的是“斜对角相邻”（2(n − 1) 种）或“中间某一整列”（n − 2 种）。"""
    return 2 * (n - 1) + (n - 2)


def count_3xn(n):
    """3 行 n 列吃 3 块、恰好剩 2 块的分类计数（n ≥ 4）：
    孤立一个角（4 个角 × 27 种第三块 − 2 种重复 − 2 种变成 3 块）、孤立一个边上的格子（3 个邻居）、
    孤立角上的多米诺（每个角 2 种）、左右切开且两边都 ≥ 3 块（每行一块、相邻行列差 ≤ 1 的路径，去掉 14 条）。"""
    N = 3 * n
    corner = 4 * (N - 3) - 2 - 2
    edge = 2 * (n - 2) + 2
    domino = 8
    paths = 3 * 3 * (n - 2) + 2 * 2 * 2          # 中间那块在第 2 到 n − 1 列时 9 条，在两端时 4 条
    big = paths - 14
    return corner + edge + domino + big, dict(corner=corner, edge=edge, domino=domino, big=big)


# ---------- 拓展：换一种“连在一起”的规则 ----------

def pieces_general(R, C, eaten, diag=False, wrap=False):
    """diag=True：斜着挨着也算连在一起（八方向）；wrap=True：左右两端接起来（圆柱）。"""
    steps = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if diag:
        steps += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    seen, n = set(), 0
    for r in range(R):
        for c in range(C):
            if (r, c) in eaten or (r, c) in seen:
                continue
            n += 1
            stack = [(r, c)]
            seen.add((r, c))
            while stack:
                x, y = stack.pop()
                for dx, dy in steps:
                    nx, ny = x + dx, y + dy
                    if wrap:
                        ny %= C
                    if 0 <= nx < R and 0 <= ny < C and (nx, ny) not in eaten and (nx, ny) not in seen:
                        seen.add((nx, ny))
                        stack.append((nx, ny))
    return n


def distribution_general(R, C, k, diag=False, wrap=False):
    cells = [(r, c) for r in range(R) for c in range(C)]
    out = {}
    for e in combinations(cells, k):
        n = pieces_general(R, C, set(e), diag, wrap)
        out[n] = out.get(n, 0) + 1
    return out, comb(R * C, k)
