"""蚂蚁爬 n 级台阶的走法数。只用来核对页面里的手算。"""
from functools import lru_cache


def count(n, steps):
    """一般的动态规划：ways[i] = Σ_{s ∈ steps} ways[i − s]。"""
    ways = [1] + [0] * n
    for i in range(1, n + 1):
        ways[i] = sum(ways[i - s] for s in steps if s <= i)
    return ways[n]


def any_steps(n):
    return 2 ** (n - 1)


def even_steps(n):
    return 0 if n % 2 else 2 ** (n // 2 - 1)


def one_two(n):
    a, b = 1, 2          # n = 1, 2
    if n == 1:
        return 1
    for _ in range(n - 2):
        a, b = b, a + b
    return b


def compositions(n, steps):
    """列出所有走法（小 n 用来核对）：每个走法是一串步长。"""
    if n == 0:
        return [[]]
    out = []
    for s in steps:
        if s <= n:
            out += [[s] + rest for rest in compositions(n - s, steps)]
    return out


def no_two_twos(n):
    """一步 1 或 2 级，但不能连续两步都是 2 级：b_n = b_{n−1} + b_{n−3}，b_0 = b_1 = 1，b_2 = 2。"""
    b = [1, 1, 2]
    for i in range(3, n + 1):
        b.append(b[i - 1] + b[i - 3])
    return b[n]


def by_moves(n):
    """一步任意级、正好 k 步的走法数 C(n − 1, k − 1)。返回 {k: 个数}。"""
    from math import comb
    return {k: comb(n - 1, k - 1) for k in range(1, n + 1)}
