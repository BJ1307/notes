"""考场版：两道题各一行。"""
from fractions import Fraction as F
E = F(7, 2) / (1 - F(1, 2))                       # 版本一：E = 3.5 + E/2
print("版本一：", E)
e = F(7, 2)                                       # 版本二：E_{k+1} = 平均 max(v, E_k)
for k in range(2, 4):
    e = sum(max(F(v), e) for v in range(1, 7)) / 6
    print(f"最多掷 {k} 次：", e)
