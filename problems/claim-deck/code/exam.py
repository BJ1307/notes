"""考场版：对手 claim k 平均付 k/p_k；让它对所有 k 相等，p_k = k/15。"""
from fractions import Fraction as F
p = {k: F(k, 15) for k in range(1, 6)}
print({k: k / p[k] for k in p})                     # 全是 15
print("上界：Σk =", sum(range(1, 6)))
