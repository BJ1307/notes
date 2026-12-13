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
