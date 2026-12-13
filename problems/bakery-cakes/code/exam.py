"""考场版：X = 1、2 各解一个一元方程；X = 10⁶ 用正态近似和边际条件 30·P(Z > z) ≈ V'（约 0.001）。"""
from fractions import Fraction as F
from math import erfc, sqrt
print("X=1 每次 1 个：V = 10 + V/2 →", F(10) / F(1, 2))
print("X=1 每次 2 个：V = 10 + V/4 + 30/4 →", (10 + F(30, 4)) / F(3, 4))
V1 = 20
print("X=2 烤 2 个：V = 10 + V/4 + V1/2 →", (10 + F(V1, 2)) / F(3, 4))
print("X=2 烤 3 个：V = 10 + V/8 + 3V1/8 + 30/8 →", (10 + F(3 * V1, 8) + F(30, 8)) / F(7, 8))
z = 0.0
while 30 * 0.5 * erfc(z / sqrt(2)) > 1e-3:        # 边际条件
    z += 0.01
sigma = sqrt(10**6 / 2)                            # 成功数的标准差 ≈ √(n/4) ≈ 707
print(f"X=1e6：z ≈ {z:.2f}，少烤 2zσ ≈ {2 * z * sigma:.0f} 个，第一批 ≈ {2e6 - 2 * z * sigma:,.0f}")
