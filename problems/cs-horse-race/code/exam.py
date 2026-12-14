"""考场版：负二项分布算到达时刻 → 两两胜率；再用 12×12 的动态规划算自选步长的最大胜率。"""
from math import comb
import numpy as np

OPT, G = {1: 0.75, 2: 0.375, 3: 0.25}, 12
pmf = {k: np.array([comb(t - 1, -(-G // k) - 1) * p ** (-(-G // k)) * (1 - p) ** (t - -(-G // k)) if t >= -(-G // k) else 0
                    for t in range(400)]) for k, p in OPT.items()}
for a in OPT:
    for b in OPT:
        if a < b:
            win = (pmf[a] * (1 - np.cumsum(pmf[b]))).sum(); tie = (pmf[a] * pmf[b]).sum()
            print(f"{a} 对 {b}：{a} 赢 {win:.4f}，平 {tie:.4f}，{b} 赢 {1 - win - tie:.4f}")

for opp, q in OPT.items():
    V = np.zeros((G + 1, G + 1))
    for x in range(G - 1, -1, -1):
        for y in range(G - 1, -1, -1):
            vals = []
            for k, p in OPT.items():
                X, Y = min(G, x + k), min(G, y + opp)
                f = lambda X, Y: 0.0 if Y >= G else (1.0 if X >= G else V[X, Y])
                vals.append((p * q * f(X, Y) + p * (1 - q) * f(X, y) + (1 - p) * q * f(x, Y)) / (1 - (1 - p) * (1 - q)))
            V[x, y] = max(vals)
    print(f"对手固定 {opp}：自选步长最大胜率 {V[0, 0]:.4f}")
