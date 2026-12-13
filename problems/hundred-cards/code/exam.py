"""考场版：写 v 的卡最多 ⌊c/v⌋ 张（这样猜 v 的期望 ≤ c/100），找最小的 c 让总张数 ≥ 100。"""
for c in (27, 28):
    counts = [c // v for v in range(1, c + 1)]
    print(c, counts, sum(counts))          # 27 → 95 张不够，28 → 101 张够
print("对方的期望 = 28/100 = 0.28 元")
