"""完全图和环上的随机游走：走遍所有点的期望步数。只用来核对页面里的手算。"""
from fractions import Fraction as F
import random


def complete_cover_return(n):
    """完全图 K_n：走遍再回到 1。(n − 1)(H_{n−1} + 1)。"""
    return (n - 1) * (sum(F(1, j) for j in range(1, n)) + 1)


def cycle_cover(n):
    return F(n * (n - 1), 2)


def sim_complete(n, trials=100000, seed=0):
    rng = random.Random(seed)
    tot = 0
    for _ in range(trials):
        cur, seen, t = 0, {0}, 0
        while len(seen) < n:
            nxt = rng.randrange(n - 1)
            cur = nxt if nxt < cur else nxt + 1
            seen.add(cur); t += 1
        while cur != 0:
            nxt = rng.randrange(n - 1)
            cur = nxt if nxt < cur else nxt + 1
            t += 1
        tot += t
    return tot / trials


def sim_cycle(n, trials=100000, seed=0):
    rng = random.Random(seed)
    tot = 0
    last = [0] * n
    for _ in range(trials):
        cur, seen, t = 0, {0}, 0
        while len(seen) < n:
            cur = (cur + (1 if rng.random() < 0.5 else -1)) % n
            seen.add(cur); t += 1
        tot += t
        last[cur] += 1
    return tot / trials, [x / trials for x in last]


def cycle_exact(n):
    """不用赌徒破产公式，直接解马尔可夫链（状态：已到过的弧 [−a, b] 和当前位置 x）。
    返回 (走遍的期望步数, 最后一个被到达的点的分布)，点按顺时针编号 0..n−1，起点是 0。"""
    import numpy as np
    states = [(a, m - 1 - a, x) for m in range(1, n) for a in range(m) for x in range(-a, m - a)]
    idx = {s: i for i, s in enumerate(states)}
    N = len(states)
    A = np.eye(N)
    rhs = np.ones(N)                      # 期望步数：E = 1 + 平均(下一状态的 E)
    last = np.zeros((N, n))               # 吸收在“只剩一个点”时，剩下的那个点
    for (a, b, x), i in idx.items():
        for nx in (x - 1, x + 1):
            na, nb = max(a, -nx), max(b, nx)
            if na + nb + 1 == n:          # 走遍了
                continue
            A[i, idx[(na, nb, nx)]] -= 0.5
            if na + nb + 1 == n - 1 and a + b + 1 < n - 1:
                last[i, (nb + 1) % n] += 0.5
    E = np.linalg.solve(A, rhs)
    B = np.eye(N)                         # 只在弧长小于 n − 1 的状态之间转移
    for (a, b, x), i in idx.items():
        if a + b + 1 == n - 1:
            continue
        for nx in (x - 1, x + 1):
            na, nb = max(a, -nx), max(b, nx)
            if na + nb + 1 < n - 1:
                B[i, idx[(na, nb, nx)]] -= 0.5
    small = [i for (a, b, x), i in idx.items() if a + b + 1 < n - 1]
    P = np.linalg.solve(B[np.ix_(small, small)], last[small])
    return E[idx[(0, 0, 0)]], P[small.index(idx[(0, 0, 0)])]


def cycle_cover_return(n):
    """环上走遍再回到起点：n(n − 1)/2 + n(n + 1)/6。"""
    return F(n * (n - 1), 2) + F(n * (n + 1), 6)


def complete_half(n):
    """完全图上到过一半（n 为偶数）的点平均几步：(n − 1)(H_{n−1} − H_{n/2})。"""
    return (n - 1) * sum(F(1, j) for j in range(n // 2 + 1, n))
