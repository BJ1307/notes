"""一颗骰子的平方、两颗之积、k 颗中位数的平方：期望怎么排（第 194 题）。
纸笔结论：E[Y²] = (E Y)² + Var(Y)。要平方的东西都以 3.5 为中心，所以基数都是 12.25，差别全在方差：
一颗骰子 Var = 35/12，乘积相当于方差 0，中位数的方差在两者之间，骰子越多越小。代码只用来核对。"""
from fractions import Fraction as F
from itertools import product
from math import comb

FACES = range(1, 7)


def die_sq():
    """E[X²] = (1 + 4 + … + 36)/6 = 91/6。"""
    return F(sum(x * x for x in FACES), 6)


def prod2():
    """E[XY] = E[X]·E[Y] = (7/2)² = 49/4（两颗独立）。"""
    return F(sum(x * y for x in FACES for y in FACES), 36)


def median_pmf(k):
    """k（奇数）颗骰子的中位数分布：P(M ≤ m) = P(至少 (k+1)/2 颗 ≤ m)。返回 {m: 概率}。"""
    need = (k + 1) // 2

    def cdf(m):
        q = F(m, 6)
        return sum(comb(k, j) * q ** j * (1 - q) ** (k - j) for j in range(need, k + 1))

    return {m: cdf(m) - cdf(m - 1) for m in FACES}


def median_sq(k):
    p = median_pmf(k)
    return sum(pr * m * m for m, pr in p.items())


def median_var(k):
    p = median_pmf(k)
    mu = sum(pr * m for m, pr in p.items())
    return sum(pr * (m - mu) ** 2 for m, pr in p.items())


def mean_sq(k):
    """k 颗的平均数的平方：12.25 + (35/12)/k。"""
    return F(49, 4) + F(35, 12) / k


def payoff_moments(game):
    """三个游戏的收益的均值和方差（逐个枚举）。game: 'sq'、'prod'、'med3'、'med5'。"""
    if game == "sq":
        vals = [F(x * x) for x in FACES]
    elif game == "prod":
        vals = [F(x * y) for x, y in product(FACES, repeat=2)]
    else:
        k = int(game[3:])
        vals = [F(sorted(r)[k // 2] ** 2) for r in product(FACES, repeat=k)]
    n = len(vals)
    m = sum(vals) / n
    return m, sum((v - m) ** 2 for v in vals) / n


# ---------- 拓展 ----------

def median_limit():
    """拓展 1：骰子越来越多时，中位数以各一半的概率是 3 或 4（P(点数 ≤ 3) 正好是一半），E[M²] → (9 + 16)/2。"""
    return F(9 + 16, 2)


def corr_product(rho):
    """拓展 2：第二颗以概率 rho 照抄第一颗、否则独立掷。E[XY] = 12.25 + rho·35/12（逐个枚举）。"""
    rho = F(rho)
    tot = F(0)
    for x in FACES:
        for y in FACES:
            p = F(1, 6) * (rho * (1 if x == y else 0) + (1 - rho) * F(1, 6))
            tot += p * x * y
    return tot
