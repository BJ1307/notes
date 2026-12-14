"""好球坏球随时停手（Shepp 的罐子，第 207 题）：g 个好球（+1）、b 个坏球（−1），不放回地摸，随时可以停。
纸笔结论：V(g, b) = max(0, g/(g+b)·(1 + V(g−1, b)) + b/(g+b)·(−1 + V(g, b−1)))，V(g, 0) = g，V(0, b) = 0。
3 好 2 坏 = 3/2，2 好 2 坏 = 2/3；26 红 26 黑 ≈ 2.6245。剩下的好球多于坏球时一定继续（摸完也赚 g − b）。
代码只用来核对。"""
from fractions import Fraction as F
from functools import lru_cache


@lru_cache(maxsize=None)
def value(g, b):
    """还剩 g 个好球、b 个坏球时，从现在起最优还能多赚多少（停下就是 0）。"""
    if g == 0:
        return F(0)
    if b == 0:
        return F(g)
    go = F(g, g + b) * (1 + value(g - 1, b)) + F(b, g + b) * (-1 + value(g, b - 1))
    return max(F(0), go)


def go_value(g, b):
    """再摸一个（然后继续最优）的价值；和 0 比决定停不停。"""
    if g == 0:
        return F(-1) if b else F(0)
    if b == 0:
        return F(g)
    return F(g, g + b) * (1 + value(g - 1, b)) + F(b, g + b) * (-1 + value(g, b - 1))


def stop_set(G, B):
    """所有可能到达的局面里，最优是停下的那些 (g, b)（g ≥ 1 才有意义）。"""
    return [(g, b) for g in range(1, G + 1) for b in range(1, B + 1) if go_value(g, b) <= 0]


def boundary(n):
    """n 好 n 坏：对每个剩余坏球数 b，最少要剩几个好球才继续摸。"""
    out = {}
    for b in range(1, n + 1):
        out[b] = min((g for g in range(1, n + 1) if go_value(g, b) > 0), default=None)
    return out


# ---------- 拓展 ----------

def one_bad(g):
    """拓展 1：只剩 1 个坏球：一直摸，只有坏球留到最后时停。V(g, 1) = (g − 1) + 1/(g + 1) = g²/(g + 1)。"""
    return F(g * g, g + 1)


def float_table(n):
    """拓展 2：浮点动态规划，n 好 n 坏以内的所有 V(g, b)，返回二维数组。"""
    import numpy as np
    V = np.zeros((n + 1, n + 1))
    for g in range(n + 1):
        V[g, 0] = g
    for b in range(1, n + 1):
        for g in range(1, n + 1):
            go = g / (g + b) * (1 + V[g - 1, b]) + b / (g + b) * (-1 + V[g, b - 1])
            V[g, b] = max(0.0, go)
    return V


def boundary_ratio(n):
    """拓展 2：停的边界上，剩下的坏球比好球多出多少，除以 √(剩下的球数)。返回若干 (剩下的球数, 比值)。"""
    import numpy as np
    V = float_table(n)
    out = []
    for b in range(10, n + 1, max(1, n // 8)):
        gs = [g for g in range(1, b + 1)
              if g / (g + b) * (1 + V[g - 1, b]) + b / (g + b) * (-1 + V[g, b - 1]) > 0]
        gmin = min(gs) if gs else None
        if gmin is None:
            continue
        g_stop = gmin - 1                                # 剩这么多好球时开始停
        if g_stop < 1:
            continue
        out.append((g_stop + b, (b - g_stop) / np.sqrt(g_stop + b)))
    return out
