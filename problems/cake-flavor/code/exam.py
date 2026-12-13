"""考场版：领先 D 个就停。成本（单位：蛋糕）= 多吃的 ≈ 0.9 × D/0.8，加上指错的 ≈ 0.8N/(1 + 9^D)。"""
for N in (100, 1000, 100000):
    costs = {D: 0.9 * D / 0.8 + 0.8 * N / (1 + 9 ** D) for D in range(1, 9)}
    print(N, min(costs, key=costs.get), {D: round(c, 1) for D, c in costs.items() if D <= 7})
# 10 个蛋糕：吃 1 个，指定它的口味：0.9 × 8 = 7.2 个，72 美元
print("10 个：", 10 * 0.9 * 8)
