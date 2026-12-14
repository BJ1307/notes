"""第二页（逐问对话）用到的小工具。

都建立在 cardmm.py 上：持仓到结算的盈亏分布、最坏的手牌、颜色和大小两注的联合对冲、
不同的第一张牌、骰子题的手算公式（幂和）、side bet 两种赔率的期望、最后一张牌的盈亏公式。"""
from fractions import Fraction as F
from math import comb

import numpy as np

import cardmm as C

CARDS = [C.parse(x) for x in C.PATH]


def position_after(n, log=None):
    """示例这一局里，翻开 n 张、这一轮的成交做完以后的持仓（份数）和成交价。"""
    log = log if log is not None else C.mock()[0]
    pos, price = {}, {}
    for L in log[:n + 1]:
        for k, side, px in L["fills"]:
            pos[k] = pos.get(k, 0) + (-1 if side == "买" else 1)   # 面试官买 = 我们卖
            price[k] = px
    return pos, price


def pnl_vector(n, pos, price):
    """翻开 n 张以后，所有可能的最终手牌，以及每手牌上合约持仓的盈亏（不含 side bet）。"""
    hands, pay = C.payoff_matrix(CARDS[:n])
    pnl = sum(c * (pay[k] - price[k]) for k, c in pos.items()) if pos else np.zeros(len(hands))
    return hands, pnl


def indicators(hands, n):
    """下一张（第 n + 1 张）是不是红牌、是不是大牌，写成 ±1。"""
    red = np.array([1.0 if h[n][1] in C.RED else -1.0 for h in hands])
    big = np.array([1.0 if h[n][0] >= 6 else -1.0 for h in hands])
    return red, big


def risk(n, pos, price, red_bet=0.0, big_bet=0.0):
    """加上下一张的颜色、大小赌注以后，总盈亏的期望、标准差、最坏、最好、亏钱的概率。
    red_bet > 0 表示赌红（< 0 赌黑）；big_bet > 0 表示赌大（< 0 赌小）。"""
    hands, pnl = pnl_vector(n, pos, price)
    red, big = indicators(hands, n)
    x = pnl + red_bet * red + big_bet * big
    return dict(mean=x.mean(), sd=x.std(), lo=x.min(), hi=x.max(), ploss=(x < 0).mean())


def worst_hands(n, pos, price, k=3):
    """盈亏最差的 k 手牌和最好的 k 手牌（只看合约）。"""
    hands, pnl = pnl_vector(n, pos, price)
    o = np.argsort(pnl, kind="stable")
    pick = lambda idx: [([C.name(c) for c in hands[i]], float(pnl[i])) for i in idx]
    return pick(o[:k]), pick(o[::-1][:k])


def joint_hedge(n, pos, price):
    """同时下颜色和大小两注、让总盈亏方差最小的金额：对两个 ±1 指标做最小二乘回归，取负号。"""
    hands, pnl = pnl_vector(n, pos, price)
    red, big = indicators(hands, n)
    X = np.c_[red - red.mean(), big - big.mean()]
    coef = -np.linalg.lstsq(X, pnl - pnl.mean(), rcond=None)[0]
    return float(coef[0]), float(coef[1])


def first_card_table(cards=("8♦", "8♥", "8♠", "8♣", "A♣")):
    """第一张是不同的牌时，四个合约（总点数、红牌点数、24/方块数、梅花最小点数）的期望和标准差。"""
    out = {}
    for c in cards:
        st = C.stats([C.parse(c)])
        out[c] = {k: st[k] for k in list(C.CONTRACTS)[:4]}
    return out


def five_r_after_two(cards):
    """翻开两张以后 5^红牌数 的期望和可能的支付（用来比较 0、1、2 张红牌）。"""
    st = C.stats([C.parse(c) for c in cards])["X5 5^红牌数"]
    r = sum(C.parse(c)[1] in C.RED for c in cards)
    return st, [5 ** (r + k) for k in range(3)]


# ---------- 骰子题的手算公式 ----------
def min_dice_by_hand():
    """min(d12, d20, d40)：令 j = 13 − k，P(min ≥ k) = j (j + 8)(j + 28) / 9600，用幂和 Σj、Σj²、Σj³ 一次加完。
    另外给出两个界：min(d12, d20)、min(d12, d40) 的期望，以及连续近似。"""
    s1, s2, s3 = sum(range(1, 13)), sum(j * j for j in range(1, 13)), sum(j ** 3 for j in range(1, 13))
    total = s3 + 36 * s2 + 224 * s1                          # j(j+8)(j+28) = j³ + 36j² + 224j
    e3 = F(total, 9600)
    e12_20 = F(s2 + 8 * s1, 240)                             # Σ j(j+8) / (12·20)
    e12_40 = F(s2 + 28 * s1, 480)                            # Σ j(j+28) / (12·40)
    cont = 12 * (1 - 1.9 / 2 + 1.08 / 3 - 0.18 / 4)          # 12 ∫₀¹ (1−u)(1−0.6u)(1−0.3u) du
    return dict(s1=s1, s2=s2, s3=s3, total=total, e3=e3, e12_20=e12_20, e12_40=e12_40, cont=cont)


def d8_variants():
    """两个 d8 的几个变体：最大值的期望（Σ P(max ≥ k)）、乘积的期望（独立所以 4.5²）。"""
    emax = sum(1 - F((k - 1) ** 2, 64) for k in range(1, 9))
    return dict(max=emax, prod=F(9, 2) ** 2)


def ladder(mid, half, lots, step=0.25):
    """一份一份地报：第 i 份（从 0 数）的买价、卖价各往外挪 i·step。返回每份的 (买价, 卖价)。"""
    return [(mid - half - i * step, mid + half + i * step) for i in range(lots)]


# ---------- side bet ----------
def side_bet_ev(p, net_win=1.0):
    """每下注 1 的期望：猜中净赚 net_win，猜错亏 1。本页默认 net_win = 1（收回 2s，净赚 s）；
    如果“赢了获得两倍筹码”指净赚 2s，就是 net_win = 2。"""
    return p * net_win - (1 - p)


def last_card_formula(pos, price, known=CARDS[:3]):
    """翻开三张以后，最后一张是 c 时合约持仓的盈亏，按“黑牌、红桃、方块”写成公式检查：
    返回 {c: 盈亏}，以及按类别的值（黑牌给出常数项，盈亏 = 常数 − 点数，A♣、2♣ 另加）。"""
    out = {}
    for c in [x for x in C.DECK if x not in known]:
        h = tuple(known) + (c,)
        out[c] = sum(n * (f(h) - price[k]) for k, n in pos.items() for kk, f in C.CONTRACTS.items() if kk == k)
    return out


def black_sum_identity(price_x1=24.0, price_x2=8.5):
    """空一份总点数（价 price_x1）、多一份红牌点数（价 price_x2）= 常数 − 黑牌点数之和。逐手检查。"""
    hands, pay = C.payoff_matrix([])
    b = np.array([sum(v for v, s in h if s not in C.RED) for h in hands])
    lhs = (price_x1 - pay["X1 总点数"]) + (pay["X2 红牌点数"] - price_x2)
    return bool(np.allclose(lhs, price_x1 - price_x2 - b)), float(b.mean()), float(b.std())


def club_min_by_hand(first_is_club=False):
    """翻开一张非梅花以后，梅花最小点数的期望：Σ_k [C(40 − k, 3) − C(29, 3)] / C(39, 3)。
    返回期望、没有梅花的概率、恰好 1、2、3 张梅花的概率。"""
    tot = comb(39, 3)
    e = sum(F(comb(40 - k, 3) - comb(29, 3), tot) for k in range(1, 11))
    p = [F(comb(10, d) * comb(29, 3 - d), tot) for d in range(4)]
    return e, p


def diamonds_by_hand(first_is_diamond=True):
    """翻开一张以后，24/方块数 的分布：剩下 39 张里方块 9 张（第一张是方块）或 10 张（不是）。"""
    k = 9 if first_is_diamond else 10
    base = 1 if first_is_diamond else 0
    tot = comb(39, 3)
    rows = []
    for d in range(4):
        p = F(comb(k, d) * comb(39 - k, 3 - d), tot)
        D = base + d
        rows.append((d, D, p, F(24, D) if D else F(0)))
    return rows, sum(p * pay for _, _, p, pay in rows)


# ---------- 拓展 ----------
def informed_ev(half, alpha, contract="X1 总点数", centre=None):
    """开局报 centre ± half、1 份。对手以概率 alpha 偷看了四张牌（只在对他有利时成交），
    否则不知情、各一半概率买或卖。返回你每次报价的期望盈亏。"""
    hands, pay = C.payoff_matrix([])
    x = pay[contract]
    c = x.mean() if centre is None else centre
    uninformed = half - abs(x.mean() - c)                      # 中心正好在期望上时就是半宽
    informed = -np.maximum(np.abs(x - c) - half, 0).mean()     # 只在报价外面成交，亏到近边的距离
    return (1 - alpha) * uninformed + alpha * informed


def informed_breakeven(alpha, contract="X1 总点数"):
    """期望为 0 的最小半宽（二分）。"""
    lo, hi = 0.0, 40.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if informed_ev(mid, alpha, contract) >= 0 else (mid, hi)
    return hi


def last_bet_two_to_one(red_bet, pos=None, price=None):
    """最后一张前赌红 red_bet，赢了净赚两倍（收回 3 倍）。返回 (期望, 标准差, 最坏)。"""
    if pos is None:
        pos, price = position_after(3)
    last = last_card_formula(pos, price)
    x = np.array([v + (2 * red_bet if c[1] in C.RED else -red_bet) for c, v in last.items()])
    return x.mean(), x.std(), x.min()
