"""百家乐和欧式轮盘：庄家优势，以及从 1500/n 出发到 1500 的几种下注法。只用来核对页面里的手算。"""
from fractions import Fraction as F
import functools

BANKER, PLAYER, TIE = 0.458597, 0.446247, 0.095156   # 8 副牌（Wizard of Odds）
T = 1500.0


def edges():
    """每押 1 块的期望损失（和局退回本金的情况算作押了但不输不赢）。"""
    banker = -(BANKER * 0.95 - PLAYER)
    player = -(PLAYER - BANKER)
    tie = -(TIE * 8 - (1 - TIE))
    roulette = 1 / 37
    return {"庄": banker, "闲": player, "和（8 赔 1）": tie, "轮盘（任何注）": roulette}


def resolved(win, lose):
    """不算和局（和局只是重来）：真正分出输赢时赢的概率。"""
    return win / (win + lose)


def bold_even(x, p, depth=60):
    """只有 1 赔 1 的注、赢的概率 p，大胆下注（每次押 min(w, T − w)）到达 T 的概率；x 是 w/T。"""
    if depth == 0:
        return 0.0
    if x >= 1 - 1e-12:
        return 1.0
    if x <= 1e-12:
        return 0.0
    if x <= 0.5:
        return p * bold_even(2 * x, p, depth - 1)
    return p + (1 - p) * bold_even(2 * x - 1, p, depth - 1)


def bold_banker(w, depth=80):
    """押庄的大胆下注：每次押 min(w, (T − w)/0.95)，赢了正好到 T。"""
    p = resolved(BANKER, PLAYER)
    if w >= T - 1e-9:
        return 1.0
    if w <= 1e-9 or depth == 0:
        return 0.0
    s = min(w, (T - w) / 0.95)
    return p * bold_banker(w + 0.95 * s, depth - 1) + (1 - p) * bold_banker(w - s, depth - 1)


def longshot(w):
    """轮盘单号（35 赔 1）的“远射”：每次押 (T − w)/35，赢了正好到 T；钱不够时全押。到达 T 的概率。"""
    return longshot_full(w)[0]


def one_shot(n):
    """轮盘押 36/n 个号码，一次就从 T/n 到 T：(36/37)/n。只有 36/n 是整数（且 n ≥ 2）时可以。"""
    return F(36, 37 * n) if n >= 2 and 36 % n == 0 else None


def longshot_formula(n):
    """远射的近似：每输一次，离目标的差距乘 36/35；大约能试 ln(n/(n − 1))/ln(36/35) 次，每次 1/37。"""
    from math import log
    return 1 - (1 - 1 / n) ** (log(37 / 36) / log(36 / 35))


def roulette_bound(n):
    """只用轮盘时的上界 36/(37n − 1)：P·T = x − (1/37)E[总押注]，输光的路径上总押注至少是 x。"""
    return F(36, 37 * n - 1)


# C 程序（code/bold.c，网格 3360）算出的最优概率，n = 1..8
DP = {1: 1.0, 2: 0.493291, 3: 0.326155, 4: 0.243921, 5: 0.194960, 6: 0.162310, 7: 0.139041, 8: 0.121615}


def longshot_full(w, m=1, slots=37, depth=400, _level=0):
    """押 m 个号码的“远射”（赔付 36/m − 1 倍，赢的概率 m/slots）：每次押正好够到 T 的钱，钱不够时全押。
    返回 (到达 T 的概率, 期望总押注)。slots = 37 是欧式轮盘，38 是美式。"""
    if w >= T - 1e-9:
        return 1.0, 0.0
    if _level > 60:
        return 0.0, 0.0
    q = m / slots
    odds = (36 - m) / m
    prob, stake, mass = 0.0, 0.0, 1.0
    for _ in range(depth):
        if w <= 1e-9:
            break
        s = min(w, (T - w) / odds)
        stake += mass * s
        if w + odds * s >= T - 1e-9:
            prob += mass * q
            mass *= 1 - q
            w -= s
        else:                                   # 全押也到不了 T：赢了变成 w(1 + odds)，从那里继续
            p2, s2 = longshot_full(w * (1 + odds), m, slots, depth, _level + 1)
            prob += mass * q * p2
            stake += mass * q * s2
            break
    return prob, stake


def longshot_exponent(m=1, slots=37):
    """远射近似 1 − (1 − 1/n)^α 里的指数 α = ln(1/(1 − q)) / ln(1 + m/(36 − m))，q = m/slots。"""
    from math import log
    return log(slots / (slots - m)) / log(36 / (36 - m))


def timid_red(x=750, target=1500):
    """每次押 1 美元红黑（赢 18/37）的胆小下注：赌徒破产公式 ((q/p)^x − 1)/((q/p)^T − 1)，用对数避免溢出。"""
    from math import log, exp
    r = log(19 / 18)
    return exp(r * x - r * target) * (1 - exp(-r * x)) / (1 - exp(-r * target))
