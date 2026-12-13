"""考场版：全是组合数。"""
from fractions import Fraction as F
from math import comb
print("正好 7 次：", F(comb(6, 3), 2 ** 6))                       # 前 6 次 3 正 3 反
for d in (0.01, 0.05):
    print(f"  p = 0.5 + {d}：", round(20 * (0.25 - d * d) ** 3, 5), "≈ 5/16 × (1 − 12δ²) =", round(5 / 16 * (1 - 12 * d * d), 5))
win, lose = comb(4, 2), comb(4, 1)                                 # 第 2–5 次：2 正 2 反 / 1 正 3 反
print("第 1 次正面、第 6 次结束时你赢：", F(win, win + lose))
