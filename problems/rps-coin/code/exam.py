"""考场版：对手实际出石头的概率至少 1/2。你只在石头和布之间混合（剪刀被石头克）。
对手反面出布：你的期望 (p布 − p石)/2；出剪刀：p石/2；出石头：p布。让前两个相等。"""
from fractions import Fraction as F
pR = F(1, 3); pP = 1 - pR                       # (pP − pR)/2 = pR/2 → pR = 1/3
vals = [pP, (pP - pR) / 2, pR / 2]              # 对手反面出 石头 / 布 / 剪刀
print(vals, "价值 =", min(vals), "→ 最多付", float(100 * min(vals)), "美元")
