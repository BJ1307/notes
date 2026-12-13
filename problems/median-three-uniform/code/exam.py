"""考场版：每段 1/3；“至少两个在低段”的概率 3(1/3)²(2/3) + (1/3)³ = 7/27。"""
from fractions import Fraction as F
q = F(1, 3)
low2 = 3 * q ** 2 * (1 - q) + q ** 3
print(low2, 1 - 2 * low2)          # 7/27，13/27
