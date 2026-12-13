"""N 人石头剪刀布淘汰赛：恰好出现两种手势时出输的那种的人出局，否则重来。只用来核对页面里的手算。"""
from fractions import Fraction as F
from math import comb
from functools import lru_cache
import random


def move_probs(n):
    """所有人均匀随机时，一轮后剩 k 人的概率（k = 1..n−1），以及重来的概率。"""
    tot = 3 ** n
    out = {k: F(3 * comb(n, k), tot) for k in range(1, n)}
    stay = 1 - sum(out.values())
    return out, stay


@lru_cache(None)
def expected_rounds(n):
    if n == 1:
        return F(0)
    out, stay = move_probs(n)
    return (1 + sum(p * expected_rounds(k) for k, p in out.items())) / (1 - stay)


def win_prob_vs_uniform(n, mine):
    """其他 n − 1 人均匀随机、你按 mine=(p石, p布, p剪) 出：只看第一轮你被淘汰、晋级、重来的概率。"""
    from itertools import product
    beats = {0: 2, 1: 0, 2: 1}            # 石赢剪，布赢石，剪赢布
    res = {"out": F(0), "advance": F(0), "replay": F(0)}
    for me in range(3):
        for others in product(range(3), repeat=n - 1):
            p = mine[me] * F(1, 3 ** (n - 1))
            s = set(others) | {me}
            if len(s) != 2:
                res["replay"] += p
            else:
                a, b = sorted(s)
                win = a if beats[a] == b else b
                res["advance" if me == win else "out"] += p
    return res


def simulate(n, games=100000, seed=0):
    rng = random.Random(seed)
    tot = 0
    for _ in range(games):
        m = n
        while m > 1:
            tot += 1
            picks = [rng.randrange(3) for _ in range(m)]
            s = set(picks)
            if len(s) == 2:
                a, b = sorted(s)
                win = a if {0: 2, 1: 0, 2: 1}[a] == b else b
                m = picks.count(win)
    return tot / games
