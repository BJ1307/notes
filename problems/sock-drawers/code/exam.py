"""考场版：某种颜色两只都被抽中的概率 C(4, x−2)/C(6, x) = x(x−1)/30，乘 3 种颜色。"""
from math import comb
for x in range(7):
    print(x, 3 * comb(4, x - 2) / comb(6, x) if x >= 2 else 0, x * (x - 1) / 10)
