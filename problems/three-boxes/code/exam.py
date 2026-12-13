"""考场版：再扔一个的期望 = (3 − 2j)/3，j 是有球的盒子数。j ≤ 1 就扔。"""
from fractions import Fraction as F
print("2 个球：", 1 + F(2, 3) - F(1, 3))                      # 第一个必中空盒
V1 = F(1, 2)                                                    # V1 = 2/3·1 + 1/3·(−1 + V1)
print("球不限：", 1 + V1)
print("n 个盒子：", [sum(F(n - 2 * j, n - j) for j in range((n + 1) // 2)) for n in range(1, 7)])
