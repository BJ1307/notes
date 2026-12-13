"""赢 0.55、输 0.45、1 赔 1 的二元赌局：Kelly、玩十次、每次押初始资金的一半。只用来核对页面里的手算。"""
from fractions import Fraction as F
from math import log, comb
import random

P = F(55, 100)


def growth(f, p=0.55):
    """每局对数增长率 g(f) = p ln(1 + f) + (1 − p) ln(1 − f)。"""
    return p * log(1 + f) + (1 - p) * log(1 - f)


def kelly(p=P):
    return 2 * p - 1


def fixed_fraction_final(f=0.1, n=10, p=0.55):
    """每局押当前资金的 f，n 局后资金（初始 1）的分布：赢 W 次时 (1 + f)^W (1 − f)^{n−W}。"""
    return [((1 + f) ** w * (1 - f) ** (n - w), comb(n, w) * p ** w * (1 - p) ** (n - w)) for w in range(n + 1)]


def fixed_dollar_final(start_units=2, n=10, p=P):
    """每局押固定金额（初始资金的一半 = 1 个单位），资金到 0 就不能再押。返回 {单位数: 概率}。"""
    dist = {start_units: F(1)}
    for _ in range(n):
        nd = {}
        for s, pr in dist.items():
            if s == 0:
                nd[0] = nd.get(0, 0) + pr
                continue
            nd[s + 1] = nd.get(s + 1, 0) + pr * p
            nd[s - 1] = nd.get(s - 1, 0) + pr * (1 - p)
        dist = nd
    return dict(sorted(dist.items()))


def summary_fixed_dollar(bankroll=100):
    d = fixed_dollar_final()
    unit = bankroll / 2
    mean = sum(unit * s * float(pr) for s, pr in d.items())
    var = sum((unit * s) ** 2 * float(pr) for s, pr in d.items()) - mean ** 2
    return mean, var ** 0.5, float(d.get(0, 0))


def simulate_fixed_dollar(games=200000, seed=0):
    rng = random.Random(seed)
    tot = ruin = 0
    for _ in range(games):
        s = 2
        for _ in range(10):
            if s == 0:
                break
            s += 1 if rng.random() < 0.55 else -1
        tot += 50 * s
        ruin += s == 0
    return tot / games, ruin / games
