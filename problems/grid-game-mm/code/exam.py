# 考场版：如果面试官给电脑，二十几行就能模拟“覆盖法”这种摆法的平均分，用来定 market 的中心
import random

import numpy as np

L = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
T = [1, 3, 5.5, 8, 10]                                   # 按 i+j 的斜带目标值：角上只给 1 和 10


def ok(g, i, v):                                         # v 能不能放进格子 i（只和同行、同列已放的牌比）
    r, c = divmod(i, 3)
    row = all(not g[r * 3 + j] or (g[r * 3 + j] < v if j < c else g[r * 3 + j] > v) for j in range(3) if j != c)
    col = all(not g[k * 3 + c] or (g[k * 3 + c] < v if k < r else g[k * 3 + c] > v) for k in range(3) if k != r)
    return not g[i] and row and col


def score(g):
    return sum(sum(g[i] for i in l) for l in L if all(g[i] for i in l))


def cover(g, left):                                      # 剩下的牌：有地方放 +1，有两个以上地方放再 +0.5
    return sum(n * ((k >= 1) + 0.5 * (k >= 2)) for v, n in left.items() if n for k in [sum(ok(g, i, v) for i in range(9))])


def pick(g, v, left):
    def val(i):
        h = g[:]
        h[i] = v
        return cover(h, left) - 3 * abs(v - T[i // 3 + i % 3]) + 0.3 * score(h)
    c = [i for i in range(9) if ok(g, i, v)]
    return max(c, key=val) if c else None


def game(rng):
    deck = [v for v in range(1, 11) for _ in range(4)]
    rng.shuffle(deck)
    g, left = [0] * 9, {v: 4 for v in range(1, 11)}
    for v in deck:
        left[v] -= 1
        i = pick(g, v, left)
        if i is None:
            break
        g[i] = v
        if all(g):
            break
    return score(g)


s = np.array([game(random.Random(k)) for k in range(3000)])
print(f"平均 {s.mean():.1f} ± {s.std() / np.sqrt(len(s)):.1f}，标准差 {s.std():.1f}，0 分的比例 {(s == 0).mean():.1%}")
