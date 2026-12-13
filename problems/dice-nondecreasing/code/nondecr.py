"""掷 n 次骰子，结果序列不降的概率。只用来核对页面里的手算。"""
from fractions import Fraction as F
from itertools import product
from math import comb


def count_nondecreasing(n=10, m=6):
    """隔板法：不降序列 ⇔ 每个点数出现几次 (c_1, …, c_m)，c 之和为 n：C(n + m − 1, m − 1)。"""
    return comb(n + m - 1, m - 1)


def p_nondecreasing(n=10, m=6):
    return F(count_nondecreasing(n, m), m ** n)


def p_strict(n=10, m=6):
    return F(comb(m, n), m ** n)


def p_monotone_either(n=10, m=6):
    """不降或不增：两边各 C(n + m − 1, m − 1)，常数序列（m 个）被数了两次。"""
    return F(2 * count_nondecreasing(n, m) - m, m ** n)


def brute(n=4, m=6):
    c = sum(all(r[i] <= r[i + 1] for i in range(n - 1)) for r in product(range(m), repeat=n))
    return F(c, m ** n)


def dp_count(n=10, m=6):
    """动态规划：ways[v] = 以点数 v 结尾的不降序列数；每多掷一次，ways[v] = ways[1] + … + ways[v]。"""
    ways = [1] * m
    for _ in range(n - 1):
        acc = 0
        for v in range(m):
            acc += ways[v]
            ways[v] = acc
    return sum(ways)
