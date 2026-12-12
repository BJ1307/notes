"""考场版：两人都按“退出价 = 2 × 自己的点数”时，点数大的人赢，付 2 × 对手点数，赚两颗骰子的差。"""
gain = sum(d1 - d2 for d1 in range(1, 7) for d2 in range(1, 7) if d1 > d2)
print(gain, gain / 36)                       # 35，每人期望 35/36 ≈ 0.97
# 天真地出到 d + 3.5：点数大的人赢，付 对手点数 + 3.5，赚 自己点数 − 3.5
naive = sum(max(d1, d2) - 3.5 for d1 in range(1, 7) for d2 in range(1, 7) if d1 != d2) / 2
print(naive / 36)                            # 每人约 0.49，点数 1、2、3 赢了会亏
