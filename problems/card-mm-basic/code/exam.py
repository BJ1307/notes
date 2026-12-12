"""考场版：所有公平价值都用“每张牌对称”和超几何分布写成分数，不用枚举。"""
from fractions import Fraction as F
from math import comb

# 骰子热身
print("d6:", F(7, 2), " 2d8:", 2 * F(9, 2), " 方差", 2 * F(63, 12))
tail = [F(13 - k, 12) * F(21 - k, 20) * F(41 - k, 40) for k in range(1, 13)]     # P(min ≥ k)
print("min(d12,d20,d40):", sum(tail), "≈", float(sum(tail)))

# 四张牌：每张牌的期望点数 5.5，红牌点数的期望 2.75
N, n = 40, 4
hyp = lambda K, d: F(comb(K, d) * comb(N - K, n - d), comb(N, n))          # 超几何：K 张里抽中 d 张
X1 = n * F(11, 2)
X2 = n * F(11, 4)
X3 = sum(F(24, d) * hyp(10, d) for d in range(1, 5))                       # 24 / 方块数
X4 = sum(F(comb(41 - k, 4) - comb(30, 4), comb(40, 4)) for k in range(1, 11))  # 梅花最小点数
X5 = sum(5 ** r * hyp(20, r) for r in range(5))                             # 5^红牌数
for name, v in (("X1", X1), ("X2", X2), ("X3", X3), ("X4", X4), ("X5", X5)):
    print(name, v, "≈", round(float(v), 3))
# 第一张翻出 8♦：剩下 39 张的点数和 212，红牌点数和 102
print("翻出 8♦ 后 X1 =", 8 + 3 * F(212, 39), "≈", round(8 + 3 * 212 / 39, 3), "；X2 =", 8 + 3 * F(102, 39), "≈", round(8 + 3 * 102 / 39, 3))
