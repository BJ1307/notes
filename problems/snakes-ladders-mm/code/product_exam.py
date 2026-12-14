import numpy as np

V = np.zeros(137)                                     # V[x]：从第 x 格出发还要几回合（x ≥ 100 时是 0）
for x in range(99, -1, -1):
    V[x] = 1 + sum(V[x + a * b] for a in range(1, 7) for b in range(1, 7)) / 36


def ev(x, a, c, S):                                   # 报 c − 1 买、c + 1 卖，最多 S 份：这一回合的期望
    tot = 0.0
    for b in range(1, 7):
        v = 1 + V[x + a * b]                          # 机器人看到两个骰子，它的估值
        if c - 1 <= v <= c + 1:                       # 在报价里面：被迫成交，平均 10(1 − 0.9^S) 份
            tot += min(c + 1 - v, v - c + 1) * 10 * (1 - 0.9 ** S)
        else:                                         # 在外面：它成交满 S 份，你每份亏到最近一边的距离
            tot -= min(abs(v - c - 1), abs(v - c + 1)) * S
    return tot / 6


def best(x, a, smax=20):                              # 网格搜中心（步长 0.05）和数量
    vals = [1 + V[x + a * b] for b in range(1, 7)]
    grid = np.arange(min(vals) - 1.5, max(vals) + 1.5, 0.05)
    return max(((ev(x, a, c, S), c, S) for c in grid for S in range(1, smax + 1)), key=lambda t: round(t[0], 9))


p = np.zeros(137)                                     # p[x]：一局里停在第 x 格的概率
p[0] = 1
for x in range(100):
    for a in range(1, 7):
        for b in range(1, 7):
            p[x + a * b] += p[x] / 36
game = sum(p[x] * sum(best(x, a)[0] for a in range(1, 7)) / 6 for x in range(100))
e, c, S = best(0, 6)
print(f"V(0) = {V[0]:.4f}；第 0 格看到 6：中心 {c:.2f}、{S} 份、期望 {e:.2f}；一局期望 {game:.2f}")
