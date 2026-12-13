"""三颗骰子之和的合约：公允价、押“小于 14”的 Kelly、看到第一颗以后。只用来核对页面里的手算。"""
from fractions import Fraction as F
from itertools import product
from math import sqrt


def p_below(limit=14, known=()):
    """已知前几颗（known）时，三颗之和 < limit 的概率。"""
    rest = 3 - len(known)
    base = sum(known)
    tot = hit = 0
    for r in product(range(1, 7), repeat=rest):
        tot += 1
        hit += base + sum(r) < limit
    return F(hit, tot)


def fair(known=()):
    return sum(known) + F(7, 2) * (3 - len(known))


def sd_remaining(known=()):
    return sqrt((3 - len(known)) * 35 / 12)


def kelly_binary(p, b):
    """赢的概率 p、赢了每 1 块赚 b（赔率 b:1）：Kelly 比例 p − (1 − p)/b，负数记 0。"""
    f = p - (1 - p) / b
    return max(f, 0)


def kelly_from_price(p, price):
    """“成立就付 1”的合约以 price 买入：赔率 b = (1 − price)/price，Kelly = (p − price)/(1 − price)。"""
    return max((p - price) / (1 - price), 0)


def kelly_linear(edge, var):
    """线性收益（价格偏离公允 edge、方差 var）的 Kelly 近似：每单位资金押 edge/var。"""
    return edge / var


def kelly_contracts(wealth=100.0, price=10.5, known=(4,)):
    """按 price 买入合约（结算 = 三颗之和），已知前几颗为 known 时，使 E[ln 资金] 最大的合约数（精确，三分搜索）。"""
    rest = 3 - len(known)
    outs = [sum(known) + sum(r) for r in product(range(1, 7), repeat=rest)]
    worst = min(s - price for s in outs)
    hi = wealth / -worst * 0.999999 if worst < 0 else 1e6
    g = lambda n: sum(__import__("math").log(wealth + n * (s - price)) for s in outs) / len(outs)
    lo = 0.0
    for _ in range(200):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if g(m1) < g(m2):
            lo = m1
        else:
            hi = m2
    n = (lo + hi) / 2
    return n if g(n) > g(0) + 1e-15 else 0.0
