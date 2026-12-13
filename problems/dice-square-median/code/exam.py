"""考场版：三个数一行算完。中位数用“至少两颗 ≤ m”的累积概率。"""
from fractions import Fraction as F
sq = F(91, 6)                                    # 1 + 4 + 9 + 16 + 25 + 36 = 91
prod = F(7, 2) ** 2                              # 独立：E[XY] = E[X]E[Y]
c = [3 * F(m, 6) ** 2 * (1 - F(m, 6)) + F(m, 6) ** 3 for m in range(7)]   # P(M ≤ m)
med3 = sum((c[m] - c[m - 1]) * m * m for m in range(1, 7))
print(sq, prod, med3, [float(v) for v in (sq, med3, prod)])
