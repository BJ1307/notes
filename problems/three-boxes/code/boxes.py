"""三个盒子扔球（第 153 题）：每个球随机落进 n 个盒子之一（等概率）。
落进空盒 +1，落进已经有球的盒子 −1。问：扔 2 个球的期望；球不限、随时可以停时的最优策略和期望。"""
from fractions import Fraction as F
from math import log
import random


def gain(n, j):
    """已经有 j 个盒子有球时，再扔一个的期望收益：空盒概率 (n − j)/n 得 +1，否则 −1。"""
    return F(n - 2 * j, n)


def fixed(n, k):
    """一定扔 k 个球的期望：2 E[有球的盒子数] − k，E[有球的盒子数] = n (1 − (1 − 1/n)^k)。"""
    D = n * (1 - (1 - F(1, n)) ** k)
    return 2 * D - k


def optimal(n):
    """球不限、随时停：从“有 j 个盒子有球”出发的最优期望 W[j]。
    继续扔：以 (n − j)/n 到 j + 1 并 +1，以 j/n 留在 j 并 −1。
    W[j] = max(0, 值)，留在原地的部分解方程：W = (n−j)/n (1 + W[j+1]) + j/n (−1 + W) → W = (n − j + (n−j) W[j+1] − j)/(n − j)。"""
    W = [F(0)] * (n + 1)
    for j in range(n - 1, -1, -1):
        cont = (F(n - 2 * j) + (n - j) * W[j + 1]) / (n - j)
        W[j] = max(F(0), cont)
    return W[0], W


def formula(n):
    """闭式：只要 j < n/2 就扔，每个“多一个有球的盒子”的阶段净赚 1 − j/(n − j) = (n − 2j)/(n − j)。"""
    return sum(F(n - 2 * j, n - j) for j in range((n + 1) // 2))


def limit_ratio():
    """n 很大时 V(n)/n → ∫_0^{1/2} (1 − 2x)/(1 − x) dx = 1 − ln 2。"""
    return 1 - log(2)


def simulate(n=3, trials=200_000, seed=1):
    """按“有球的盒子数 < n/2 就继续扔”模拟。"""
    rng = random.Random(seed)
    tot = 0
    for _ in range(trials):
        full = set()
        s = 0
        while 2 * len(full) < n:
            b = rng.randrange(n)
            s += 1 if b not in full else -1
            full.add(b)
        tot += s
    return tot / trials
