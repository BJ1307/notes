"""第 105 题：d9 骰子的做市、对冲和重掷（Jane Street onsite）。

X 是一个公平 9 面骰（1 到 9），D = |X − 5|。所有函数都用 Fraction，结果是精确分数。
"""
from fractions import Fraction as Fr

FACES = range(1, 10)
P = Fr(1, 9)


def E(f):
    """期望：九个面各 1/9。"""
    return sum(P * f(x) for x in FACES)


def var(f):
    m = E(f)
    return E(lambda x: (f(x) - m) ** 2)


def cov(f, g):
    mf, mg = E(f), E(g)
    return E(lambda x: (f(x) - mf) * (g(x) - mg))


X = lambda x: Fr(x)            # noqa: E731
SQ = lambda x: Fr(x * x)       # noqa: E731
D = lambda x: Fr(abs(x - 5))   # noqa: E731


def kelly_size(edge, variance, bankroll=100):
    """小优势下的 Kelly 张数：bankroll × 优势 / 方差（对数财富的二阶近似）。"""
    return bankroll * edge / variance


def hedge_ratio(target, tool):
    """让 Var(target − h·tool) 最小的 h = Cov / Var。"""
    return cov(target, tool) / var(tool)


def residual_var(target, *tools):
    """用若干工具做最小二乘对冲后剩下的方差（tools 最多两个，够用了）。"""
    if len(tools) == 1:
        return var(target) - cov(target, tools[0]) ** 2 / var(tools[0])
    a, b = tools
    vaa, vbb, vab = var(a), var(b), cov(a, b)
    ca, cb = cov(target, a), cov(target, b)
    det = vaa * vbb - vab * vab
    ha, hb = (ca * vbb - cb * vab) / det, (cb * vaa - ca * vab) / det
    return var(lambda x: target(x) - ha * a(x) - hb * b(x)), ha, hb


def book(x, sq=0, sq_price=0, nx=0, x_price=0, nd=0, d_price=0):
    """持仓在结果 x 下的盈亏。数量为正表示买入（多头），负表示卖出（空头）。"""
    return sq * (x * x - sq_price) + nx * (x - x_price) + nd * (abs(x - 5) - d_price)


def reroll_value(payoff, cost, tol=Fr(1, 10 ** 9)):
    """每次看完结果都可以花 cost 重掷（次数不限）时的价值 V：V = E[max(payoff, V − cost)]。

    门槛策略：结果低于 V − cost 就重掷。用不动点迭代，再精确求解对应的线性方程。
    """
    vals = [Fr(payoff(x)) for x in FACES]
    v = sum(vals) * P
    for _ in range(100):
        keep = [u for u in vals if u >= v - cost]
        m = len(keep)
        # V = (sum(keep) + (9 − m)(V − cost)) / 9  ⇒  V = (sum(keep) − (9 − m)·cost) / m
        new = (sum(keep) - (9 - m) * cost) / m
        if new == v:
            break
        v = new
    keep = [x for x in FACES if Fr(payoff(x)) >= v - cost]
    return v, keep, Fr(9 - len(keep), len(keep))   # 价值、保留的结果、期望重掷次数


def upfront_values(payoff, n_max=4):
    """事先买 N 次重掷（免费使用）时的价值 V_N：V_0 = E[payoff]，V_N = E[max(payoff, V_{N−1})]。"""
    vals = [Fr(payoff(x)) for x in FACES]
    out = [sum(vals) * P]
    for _ in range(n_max):
        out.append(sum(max(u, out[-1]) for u in vals) * P)
    return out


def log_plan(n, price=Fr(49, 10), cost=10, w0=100):
    """卖出 n 份 X（价格 price），看完结果可以按次花 cost 重掷；最大化 E[log 财富]（输光是不可接受的）。

    动态规划：状态是“已经重掷了 k 次、这次掷出 x”。返回 (E[log W], 等价确定收益, 期望收益, 期望重掷次数, 第一次掷出哪些结果就停)。
    """
    import math
    K = w0 // cost
    cont = {K + 1: -math.inf}
    stop_set = {}
    for k in range(K, -1, -1):
        vals = []
        for x in FACES:
            w = w0 - cost * k + n * (price - x)
            stop = math.log(w) if w > 0 else -math.inf
            go = cont[k + 1]
            vals.append(max(stop, go))
            stop_set[k, x] = stop >= go
        cont[k] = sum(vals) / 9
    p, ev, er = 1.0, 0.0, 0.0
    for k in range(K + 1):
        nxt = 0.0
        for x in FACES:
            if stop_set[k, x] or k == K:
                ev += p / 9 * float(n * (price - x) - cost * k)
            else:
                nxt += p / 9
        er += nxt
        p = nxt
    ce = math.exp(cont[0]) - w0 if cont[0] > -math.inf else -math.inf
    return cont[0], ce, ev, er, [x for x in FACES if stop_set[0, x]]
