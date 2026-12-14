"""考场版：不玩时的公平价值用公式；玩的时候用一个 20 行的模拟。"""
import numpy as np
from itertools import combinations

v = range(1, 14)
print("随机一条线：", np.mean([a * b * c for a, b, c in combinations(v, 3)]))
for m in (1, 7, 13):
    thru = m * np.mean([a * b for a, b in combinations([x for x in v if x != m], 2)])
    avoid = np.mean([a * b * c for a, b, c in combinations([x for x in v if x != m], 3)])
    print(f"中间是 {m}：过中间 {thru:.1f}，不过中间 {avoid:.1f}")
print("3 张里最大的期望 3·14/4 =", 3 * 14 / 4, "；6 张里最小的期望 14/7 =", 14 / 7)

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8)]
rng, out = np.random.default_rng(0), []
for _ in range(20000):
    g = list(rng.permutation(13)[:9] + 1)
    est = [7.0] * 9; est[4] = g[4]                       # 只用中间牌和“换出去的大牌、换进来的小牌”
    L = (0, 1, 2)
    for _r in range(2):
        i = max(L, key=lambda p: g[p]); j = min((p for p in range(9) if p not in L), key=lambda p: g[p])
        if g[j] < g[i]:
            g[i], g[j] = g[j], g[i]; est[i], est[j] = 2.0, 10.5
        L = next((c for c in LINES if i in c and j not in c and c != L), (6, 7, 8))
    best = max(LINES, key=lambda c: est[c[0]] * est[c[1]] * est[c[2]])
    out.append(g[best[0]] * g[best[1]] * g[best[2]])
print("简化策略（不翻牌）的平均得分：", round(np.mean(out), 1), " 95% 区间：", np.percentile(out, [2.5, 97.5]))
