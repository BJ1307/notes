"""重现 100 次抛硬币：每一步选 n、抛一次、写下 n 个这次的结果。只用来核对页面里的手算。"""
from fractions import Fraction as F
from math import comb
from functools import lru_cache
import random


def p_exact_sequence(N=100):
    """按段数走：每段一次、对的概率 1/2。对随机的原序列平均：E[2^{−段数}] = (1/2)(3/4)^{N−1}。"""
    return F(1, 2) * F(3, 4) ** (N - 1)


def euclid_steps(a, b):
    """相减形式的辗转相除：从 (a, b) 到两数相等要减几次。"""
    L = 0
    while a != b:
        if a < b:
            b -= a
        else:
            a -= b
        L += 1
    return L


def flips_min_strategy(a, b):
    """每次选 n = min(还差的正面, 还差的反面)：期望抛几次（一次尝试内），= 3 − 2^{−L}。"""
    if a == 0 or b == 0:
        return F(1)
    return 3 - F(1, 2 ** euclid_steps(a, b))


@lru_cache(None)
def flips_dp(a, b):
    """所有“不冒险”的策略（每次 n ≤ min）里期望抛几次最少（动态规划）。"""
    if a == 0 or b == 0:
        return F(1)
    return 1 + min((flips_dp(a - n, b) + flips_dp(a, b - n)) / 2 for n in range(1, min(a, b) + 1))


def average_flips(N=100):
    return sum(comb(N, h) * flips_min_strategy(h, N - h) for h in range(N + 1)) / 2 ** N


def simulate_count_version(N=100, trials=100000, seed=0):
    rng = random.Random(seed)
    succ = flips = 0
    for _ in range(trials):
        h = sum(rng.random() < 0.5 for _ in range(N))
        a, b = h, N - h
        while True:
            if a == 0 or b == 0:
                need_heads = a > 0
                flips += 1
                succ += (rng.random() < 0.5) == need_heads or (a == 0 and b == 0)
                break
            n = min(a, b)
            flips += 1
            if rng.random() < 0.5:
                a -= n
            else:
                b -= n
    return succ / trials, flips / trials
