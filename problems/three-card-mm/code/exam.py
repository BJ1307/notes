"""考场上的写法：三人抽牌做市（实数报价）。"""
from fractions import Fraction as F
from itertools import product

cards = range(1, 11)
# 1) 什么都不知道报一次价 m：对方是知情的，平均亏 E|v − m|，v = c + 11；中位数 16.5 最好
loss = lambda m: sum(abs(c + 11 - F(m)) for c in cards) / 10
print("报 16.5 平均亏", loss(F(33, 2)), "；报 15.5 平均亏", loss(F(31, 2)))
# 2) 问出牌：二分查找 16.5 → 14.5 / 18.5 → ……，10 张牌平均 3.4 次、最多 4 次
# 3) 三张都知道以后：对第 i 个人报 v_i ∓ ε，每次赚 |另外两张之和 − 11|
d = [abs(a + b - 11) for a, b in product(cards, cards)]
print("知道 S 以后每人每次平均赚", F(sum(d), 100), "（实数）", F(sum(max(x - 1, 0) for x in d), 100), "（整数）")
for hand in ((3, 10, 6), (2, 1, 1)):
    S = sum(hand)
    print(hand, "S =", S, "每轮能赚", [abs(S - (c + 11)) for c in hand], "合计", sum(abs(S - c - 11) for c in hand))
