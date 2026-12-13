"""考场版：每枚硬币只看“差” g = 9, 7, 5, 3, 1。"""
from fractions import Fraction as F
g = [9, 7, 5, 3, 1]
print("期望：", sum(F(11, 2) for _ in g))                                     # 每枚 11/2
marg = sorted(((F(x, 2 ** (c + 1)), x, c) for x in g for c in range(1, 6)), reverse=True)[:5]
print("提前分配：", [(x, c) for _, x, c in marg], "多赚", sum(v for v, _, _ in marg))   # 边际 g/2^{c+1}
print("1 张灵活：", F(1, 2) * sum(F(x, 2 ** (i + 1)) for i, x in enumerate(g)))    # ½ E[最大的低差]
print("无限张：", sum(F(x, 2) for x in g))
