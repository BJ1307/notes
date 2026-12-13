"""六个球组成单调序列（第 213 题）：从 1–30 里不放回抽 6 个，按抽出顺序排。严格递增或严格递减就赢 150，否则输 1。
纸笔结论：6 个不同的数，抽出顺序在 6! = 720 种排列里等可能（1–30 是多少无关紧要）。赢的排列只有 2 种：
P = 1/360，净期望 (150·2 − 718)/720 = −209/360 ≈ −0.58，不玩；公平奖金 359。
追问：再加“最多交换一对位置就能变成严格递增”：1 + C(6, 2) = 16 种，加上递减共 17 种，公平奖金 703/17 ≈ 41.35。
代码只用来核对。"""
from fractions import Fraction as F
from itertools import combinations, permutations
from math import comb, factorial
import random


def is_inc(p):
    return all(p[i] < p[i + 1] for i in range(len(p) - 1))


def is_dec(p):
    return all(p[i] > p[i + 1] for i in range(len(p) - 1))


def one_swap_to_inc(p, adjacent=False):
    """最多交换一对位置（adjacent=True 时只允许相邻两个）就严格递增。"""
    if is_inc(p):
        return True
    n = len(p)
    pairs = [(i, i + 1) for i in range(n - 1)] if adjacent else combinations(range(n), 2)
    for i, j in pairs:
        q = list(p); q[i], q[j] = q[j], q[i]
        if is_inc(q):
            return True
    return False


def count_wins(n=6, swap=False, adjacent=False):
    wins = 0
    for p in permutations(range(n)):
        if is_inc(p) or is_dec(p) or (swap and one_swap_to_inc(p, adjacent)):
            wins += 1
    return wins


def fair_prize(wins, n=6, lose=1):
    """公平奖金 X：wins·X = (n! − wins)·lose。"""
    return F(factorial(n) - wins, wins) * lose


def ev(prize, wins, n=6):
    N = factorial(n)
    return F(prize * wins - (N - wins), N)


def simulate(trials=400000, seed=1, swap=False):
    """真的从 1–30 里抽 6 个（核对“30 无关”）。"""
    rng = random.Random(seed)
    hit = 0
    for _ in range(trials):
        s = rng.sample(range(1, 31), 6)
        hit += is_inc(s) or is_dec(s) or (swap and one_swap_to_inc(s))
    return hit / trials
