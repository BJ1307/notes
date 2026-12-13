"""考场版：第 3 题、第 4(2) 题和 Extra 的数。"""
from math import comb, e
# 第 3 题：对手 U(50,100)，报 b 赢的概率 (b − 49)/51，收益 (100 − b)(b − 49)/51，b = 74 或 75
print(max(((100 - b) * (b - 49) / 51, b) for b in range(50, 101)))
# 第 4(2) 题：报 0 或 50 各一半；对手报 1 得 99/2 = 49.5，报 51 得 49，所以报 1；你在报 50 时赢 50
print("两点：", 0.5 * (100 - 50))
# Extra：对手在报 1 到 100 − K 之间都得 K；你的收益 ≈ K ln(100/K)，K = 100/e 时最大
print("上界（连续近似）：", 100 / e)
K = 36
print("离散 K = 36：", sum((min(1, K / (100 - c)) if c < 100 else 1) - K / 99 for c in range(2, 101)))
# 面经 3：对手 U(1,100) / 两个对手 / U(1,200)
print(max(((100 - a) * a / 100, a) for a in range(101)), max(((100 - a) * (a / 100) ** 2, a) for a in range(101)))
# 对手看 n 枚，e = 100 + h − n/2 ≥ 100 时抢；你报 99 在 h < n/2 时赚 1 + h − n/2
print([sum(comb(n, h) * (1 + h - n / 2) for h in range(n + 1) if h < n / 2) / 2 ** n for n in range(1, 9)])
