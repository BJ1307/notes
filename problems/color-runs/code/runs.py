"""3 张红、4 张黑洗好；每人从上面连续拿同一种颜色的牌，拿到颜色变了就把剩下的牌交给下一个人。只用来核对页面里的手算。"""
from fractions import Fraction as F
from itertools import permutations
from functools import lru_cache
import random


def arrangements(r=3, b=4):
    """所有不同的排列（红 R、黑 B），每种等可能。"""
    return sorted(set(permutations("R" * r + "B" * b)))


def runs(seq):
    out = [[seq[0]]]
    for c in seq[1:]:
        if c == out[-1][0]:
            out[-1].append(c)
        else:
            out.append([c])
    return out


def stats(r=3, b=4):
    arr = arrangements(r, b)
    n = len(arr)
    last_black = F(sum(s[-1] == "B" for s in arr), n)
    last_len = F(sum(len(runs(s)[-1]) for s in arr), n)
    people = F(sum(len(runs(s)) for s in arr), n)
    return n, last_black, last_len, people


@lru_cache(None)
def reshuffle_last_black(r, b):
    """每次交牌前都重新洗。返回最后一张是黑的概率（等于红先拿完的概率）。"""
    if r == 0:
        return F(1)
    if b == 0:
        return F(0)
    n = r + b
    tot = F(0)
    # 上面是红的一段：恰好 k 张红
    p = F(1)
    for k in range(1, r + 1):
        p *= F(r - k + 1, n - k + 1)              # 前 k 张都是红
        stop = F(b, n - k) if k < r else F(1)     # 第 k+1 张是黑（或红已拿完）
        tot += p * stop * reshuffle_last_black(r - k, b)
    p = F(1)
    for k in range(1, b + 1):
        p *= F(b - k + 1, n - k + 1)
        stop = F(r, n - k) if k < b else F(1)
        tot += p * stop * reshuffle_last_black(r, b - k)
    return tot


def simulate_reshuffle(r=3, b=4, games=200000, seed=0):
    rng = random.Random(seed)
    hit = 0
    for _ in range(games):
        rr, bb, last = r, b, None
        while rr + bb:
            deck = ["R"] * rr + ["B"] * bb
            rng.shuffle(deck)
            c = deck[0]
            k = 1
            while k < len(deck) and deck[k] == c:
                k += 1
            if c == "R":
                rr -= k
            else:
                bb -= k
            last = c
        hit += last == "B"
    return hit / games
