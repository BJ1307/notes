"""考场版：一步法“手里的钱 ≥ 剩下的绿球（的总价值）就停”。蓝球前永远不停（蓝球的赚和红球的亏抵消，绿球白赚）。"""
from fractions import Fraction as F
print("没有蓝球：", F(50 * 50, 100))                                     # 摸到 50 个绿球停
# 蓝球让奖金翻倍：g_B 均匀 0..99
print("奖金翻倍：", sum(F(100 * 50, 101) if g < 50 else F(2 * g * (100 - g), 101) for g in range(100)) / 100)
# 蓝球只把当前的钱翻倍：再摸 a* = ⌈(99 − 3 g_B)/2⌉ 个绿球
tot = 0
for g in range(100):
    a = max(0, -(-(99 - 3 * g) // 2))
    tot += F((2 * g + a) * (100 - g - a), 101)
print("当前的钱翻倍：", tot / 100, float(tot / 100))
