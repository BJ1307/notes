"""掷 n 次骰子，出现的不同点数个数。只用来核对页面里的手算。"""
from fractions import Fraction as F
from itertools import product
from math import comb, factorial


def expected_distinct(n=10, m=6):
    """指示变量：E[K] = m (1 − (1 − 1/m)^n)。"""
    return m * (1 - F(m - 1, m) ** n)


def stirling2(n, k):
    """第二类 Stirling 数：n 个有标号的球分成 k 个非空无标号组。"""
    s = [[0] * (k + 1) for _ in range(n + 1)]
    s[0][0] = 1
    for i in range(1, n + 1):
        for j in range(1, k + 1):
            s[i][j] = j * s[i - 1][j] + s[i - 1][j - 1]
    return s[n][k]


def distinct_dist(n=10, m=6):
    """P(K = k) = C(m, k) k! S(n, k) / m^n。"""
    return {k: F(comb(m, k) * factorial(k) * stirling2(n, k), m ** n) for k in range(1, m + 1)}


def variance_distinct(n=10, m=6):
    """Var K = m q + m(m − 1) r − (m q)^2，q = P(某面出现)，r = P(两面都出现)。"""
    q = 1 - F(m - 1, m) ** n
    r = 1 - 2 * F(m - 1, m) ** n + F(m - 2, m) ** n
    return m * q + m * (m - 1) * r - (m * q) ** 2


def brute(n=4, m=6):
    tot = sum(len(set(r)) for r in product(range(m), repeat=n))
    return F(tot, m ** n)
