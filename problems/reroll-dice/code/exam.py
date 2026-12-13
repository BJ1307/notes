"""考场版：对手“1 到 3 重掷”。他最后的点数：1、2、3 各 1/12，4、5、6 各 1/4。
我手里是 4：留下的赢面 = P(他 < 4) + P(他 = 4)/2；重掷的赢面 = 六个点数赢面的平均。"""
from fractions import Fraction as F
opp = {1: F(1, 12), 2: F(1, 12), 3: F(1, 12), 4: F(1, 4), 5: F(1, 4), 6: F(1, 4)}
keep = lambda v: sum(p for b, p in opp.items() if b < v) + opp[v] / 2
print("留下 4：", keep(4), " 重掷：", sum(keep(v) for v in range(1, 7)) / 6)   # 3/8 和 3/8
print("连续版本的阈值：", (5 ** 0.5 - 1) / 2)                               # t² + t − 1 = 0
