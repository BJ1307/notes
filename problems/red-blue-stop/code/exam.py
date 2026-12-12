"""考场版：R 红 B 蓝，红牌让分数 k 变 −k。只看一步：k < b/(2r) 就翻，否则停。精确算期望。"""
from fractions import Fraction as F
R, B = 1, 10
ev, p, k = F(0), F(1), 0                               # p：到现在为止全是蓝的概率
while k < F(B - k, 2 * R):                             # 还剩 B − k 张蓝、R 张红
    n = R + B - k
    ev += p * F(R, n) * (-k)                           # 这一张是红：分数变 −k
    p *= F(B - k, n)                                   # 这一张是蓝：继续
    k += 1
print(k, ev + p * k)                                   # 停在 4 分，期望 2
