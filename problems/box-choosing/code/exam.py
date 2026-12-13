"""考场版：①流体近似 p_k ∝ k；②倒推三步；③无差别方程 m = 9(v − 1.5)/1.5。"""
from fractions import Fraction as F
print("① 概率", [F(k, 15) for k in range(1, 6)], "每人约", F(15, 45))
V2 = F(4, 5) * 4 + F(1, 5) * 3
print("② 价值", F(20, 45) * 5 + F(25, 45) * V2, "单独改选 4：", 4)
print("③ 选 5、4 的人数", [9 * (v - F(3, 2)) / F(3, 2) for v in (5, 4)], "选 3 的人数", 9)
