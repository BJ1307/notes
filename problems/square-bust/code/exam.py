"""考场版：主问题只看一步，累计 s < 8 就掷；再精确算一遍期望。"""
from fractions import Fraction as F
V = {}
for s in range(20, -1, -1):                       # 累计 ≥ 8 停；小于 8 掷
    V[s] = F(s) if s >= 8 else sum(V[s + r] for r in (2, 3, 5, 6)) / 6
print(V[0], float(V[0]))                          # 2393/648 ≈ 3.693
