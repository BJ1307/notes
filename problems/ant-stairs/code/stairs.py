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
