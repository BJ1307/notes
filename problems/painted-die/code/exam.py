"""考场版：手算几个画法打中 10 的概率。f(s) 从 10 往回算：f(10) = 1，超过 10 是 0。"""
from fractions import Fraction as F

def hit(nz):
    f = {10: F(1)}
    for s in range(9, -1, -1):
        f[s] = sum((f[s + v] for v in nz if s + v <= 10), F(0)) / len(nz)
    return f[0]

for nz in [(2, 2, 2, 2), (4, 4), (8,), (5, 3), (7, 1), (6, 2), (10, 10, 1), (5, 5, 5, 5, 1)]:
    print(nz, hit(nz))
