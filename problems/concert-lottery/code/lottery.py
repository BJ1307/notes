"""演唱会抽票：排队顺序随机；轮到你时剩下的票不够你要的数量，订单作废。只用来核对页面里的手算。"""
from fractions import Fraction as F
from math import comb
import random


def fan_prob(r, fans=200, tickets=50):
    """其他人都只要 1 张时，你要 r 张能拿到的概率：前面的人不超过 tickets − r 个，位置 ≤ tickets − r + 1。"""
    return F(max(tickets - r + 1, 0), fans)


def scalper_profit(r, price=50, people=200, tickets=50):
    """黄牛要 r 张、每张卖 price：期望利润 = price × r × P(成功)。"""
    return price * r * fan_prob(r, people, tickets)


def best_scalper(price=50):
    vals = {r: scalper_profit(r, price) for r in range(1, 51)}
    best = max(vals.values())
    return best, [r for r, v in vals.items() if v == best], vals


def sub_value_deterministic(N, value=200, fee=150, slots=25):
    """N 个人报名（N > slots）：每个报名者抽中订阅的概率 slots/N，费用不退。"""
    return value * min(1, F(slots, N)) - fee


def binomial_values(p, fans=200, slots=25, value=200, fee=150):
    """精确版本：其余 199 人各以概率 p 报名，S ~ Bin(199, p)。返回 (报名的期望, 不报名的期望)。

    报名：总报名人数 S + 1，抽中订阅的概率 min(1, 25/(S + 1))，抽中就有 2 张票（值 200）；费用 150 不管抽没抽中都付。
    不报名：订阅的 min(S, 25) 人占掉前面的位置，剩下 25 − S 个位置（如果 S < 25）在 200 − S 个没订阅的人里随机。
    """
    n = fans - 1
    es = en = 0.0
    for s in range(n + 1):
        w = comb(n, s) * p ** s * (1 - p) ** (n - s)
        es += w * (value * min(1.0, slots / (s + 1)) - fee)
        en += w * (value * max(slots - s, 0) / (fans - s))
    return es, en


def binomial_equilibrium(lo=0.05, hi=0.4):
    for _ in range(80):
        mid = (lo + hi) / 2
        es, en = binomial_values(mid)
        lo, hi = (mid, hi) if es > en else (lo, mid)
    return (lo + hi) / 2


def simulate_scalper(r, games=200000, seed=0):
    rng = random.Random(seed)
    tot = 0
    for _ in range(games):
        k = rng.randint(1, 200)            # 黄牛的位置
        left = max(50 - (k - 1), 0)
        tot += 50 * r if left >= r else 0
    return tot / games
