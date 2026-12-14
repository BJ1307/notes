"""基础做市游戏：骰子热身 + 40 张牌（A–10，四种花色）抽 4 张的合约。

合约（都按最终 4 张牌结算）：
  X1 四张点数之和；X2 红牌点数之和；X3 = 24 / 方块张数（没有方块付 0）；
  X4 梅花的最小点数（没有梅花付 0）；X5 = 5 ^ 红牌张数。
所有条件期望都是对“剩下的牌里抽剩下的几张”的全部组合精确枚举。"""
from fractions import Fraction as F
from itertools import combinations

import numpy as np

SUITS = "♠♥♦♣"                                   # ♥♦ 红，♠♣ 黑
DECK = [(v, s) for s in SUITS for v in range(1, 11)]
RED = set("♥♦")


def name(c):
    return f"{'A' if c[0] == 1 else c[0]}{c[1]}"


def parse(txt):
    """'8♦' → (8, '♦')；'A♠' → (1, '♠')。"""
    v = 1 if txt[:-1] == "A" else int(txt[:-1])
    return (v, txt[-1])


CONTRACTS = {
    "X1 总点数": lambda h: sum(v for v, s in h),
    "X2 红牌点数": lambda h: sum(v for v, s in h if s in RED),
    "X3 24/方块数": lambda h: (24 / sum(s == "♦" for v, s in h)) if any(s == "♦" for v, s in h) else 0.0,
    "X4 梅花最小点数": lambda h: min([v for v, s in h if s == "♣"], default=0),
    "X5 5^红牌数": lambda h: 5 ** sum(s in RED for v, s in h),
}


def outcomes(known):
    """已知 known 这几张，剩下的牌里抽 4 − len(known) 张的所有组合（等可能）。"""
    rest = [c for c in DECK if c not in known]
    return [tuple(known) + combo for combo in combinations(rest, 4 - len(known))]


def stats(known):
    """每个合约在已知 known 时的条件期望和标准差。"""
    hands = outcomes(known)
    out = {}
    for k, f in CONTRACTS.items():
        x = np.array([f(h) for h in hands], float)
        out[k] = (x.mean(), x.std())
    return out


def payoff_matrix(known):
    """所有可能的最终手牌 × 合约支付（用来算持仓的盈亏分布）。"""
    hands = outcomes(known)
    return hands, {k: np.array([f(h) for h in hands], float) for k, f in CONTRACTS.items()}


def next_card_split(known, position, prices):
    """按下一张牌的颜色、大小分组，算持仓（合约部分）的条件期望盈亏。position[合约] = 份数，prices[合约] = 成交价。
    由对称性，“下一张是 c”时剩下的牌的分布，和“c 在抽到的牌里”时其余牌的分布一样，
    所以 E[盈亏 | 下一张 = c] = 所有含 c 的手牌上的平均。"""
    hands, pay = payoff_matrix(known)
    pnl = sum(n * (pay[k] - prices[k]) for k, n in position.items()) if position else np.zeros(len(hands))
    rest = [c for c in DECK if c not in known]
    idx = {c: i for i, c in enumerate(rest)}
    has = np.zeros((len(hands), len(rest)), bool)
    for r, h in enumerate(hands):
        for c in h[len(known):]:
            has[r, idx[c]] = True
    cond = np.array([pnl[has[:, i]].mean() for i in range(len(rest))])    # E[盈亏 | 下一张 = c]
    red = np.array([c[1] in RED for c in rest]); big = np.array([c[0] >= 6 for c in rest])
    return {"红": cond[red].mean(), "黑": cond[~red].mean(), "大": cond[big].mean(), "小": cond[~big].mean(),
            "P红": red.mean(), "P大": big.mean(), "均值": pnl.mean(), "标准差": pnl.std(), "按牌": dict(zip(rest, cond))}


def hedge_bets(split):
    """用颜色和大小的 side bet 抵消“下一张”对持仓的影响：赌 s 块在某一边，这一边 +s、另一边 −s。
    让两边的期望盈亏相等：颜色 s = (黑 − 红)/2（正数表示赌红）；大小同理。"""
    return (split["黑"] - split["红"]) / 2, (split["小"] - split["大"]) / 2


# ---------- 骰子热身 ----------
def die_stats(n):
    """一个 n 面骰：期望 (n+1)/2，方差 (n²−1)/12。"""
    return F(n + 1, 2), F(n * n - 1, 12)


def min_dice(sizes=(12, 20, 40)):
    """几个骰子的最小值：E = Σ_k P(min ≥ k)，P(min ≥ k) = Π (n − k + 1)/n。返回期望和方差（精确分数）。"""
    m = min(sizes)
    tail = [np.prod([F(n - k + 1, n) for n in sizes]) for k in range(1, m + 1)]
    e = sum(tail)
    e2 = sum((2 * k - 1) * tail[k - 1] for k in range(1, m + 1))    # E[X²] = Σ (2k − 1) P(X ≥ k)
    return e, e2 - e * e


def quote(mean, sd):
    """报价：中点 = 期望四舍五入到 0.5；宽度约 0.7 个标准差（至少 1）。"""
    mid = round(2 * mean) / 2
    w = max(1.0, round(0.7 * sd))
    return mid - w / 2, mid + w / 2


PATH = ["8♦", "3♣", "10♥", "6♠"]                  # 本页的示例：四张牌依次翻开
# 面试官的交易：(翻开几张以后, 合约, 方向)；方向 "买" 表示面试官在我们的卖价买入（我们卖出）
TRADES = [(0, "X1 总点数", "买"), (0, "X2 红牌点数", "卖"),
          (1, "X3 24/方块数", "卖"), (1, "X4 梅花最小点数", "买"),
          (2, "X5 5^红牌数", "买")]


def mock(path=PATH, trades=TRADES):
    """按示例走一遍：每一轮的估值、报价、成交、持仓，以及每轮翻牌前用来对冲的 side bet。
    side bet 在颜色、大小上各下一注：金额取让“下一张”两种情形的期望盈亏相等的数，取整到 0.5。"""
    cards = [parse(x) for x in path]
    pos, price, bets, log = {}, {}, [], []
    for n in range(4):
        known = cards[:n]
        st = stats(known)
        qt = {k: quote(*st[k]) for k in st}
        fills = []
        for when, k, side in trades:
            if when == n:
                px = qt[k][1] if side == "买" else qt[k][0]
                pos[k] = pos.get(k, 0) + (-1 if side == "买" else 1)
                price[k] = px
                fills.append((k, side, px))
        sp = next_card_split(known, pos, price)
        col, siz = hedge_bets(sp)
        col, siz = round(2 * col) / 2, round(2 * siz) / 2
        nxt = cards[n]
        if col:
            bets.append(("颜色", "红" if col > 0 else "黑", abs(col), n))
        if siz:
            bets.append(("大小", "大" if siz > 0 else "小", abs(siz), n))
        log.append(dict(n=n, known=[name(c) for c in known], stats=st, quotes=qt, fills=fills, pos=dict(pos), split=sp,
                        bet_color=col, bet_size=siz, next=name(nxt)))
    final = {k: f(cards) for k, f in CONTRACTS.items()}
    trade_pnl = {k: pos[k] * (final[k] - price[k]) for k in pos}
    bet_pnl = []
    for kind, side, amt, n in bets:
        c = cards[n]
        win = (c[1] in RED) if side == "红" else (c[1] not in RED) if side == "黑" else (c[0] >= 6) if side == "大" else (c[0] <= 5)
        p_win = None
        rest = [x for x in DECK if x not in cards[:n]]
        if side in ("红", "黑"):
            p_win = sum((x[1] in RED) == (side == "红") for x in rest) / len(rest)
        else:
            p_win = sum((x[0] >= 6) == (side == "大") for x in rest) / len(rest)
        bet_pnl.append((kind, side, amt, n, amt if win else -amt, amt * (2 * p_win - 1)))
    return log, final, price, pos, trade_pnl, bet_pnl


# ---------- 拓展 ----------

def expect(known, f):
    """任意支付 f(手牌) 在已知 known 这几张时的条件期望（精确枚举）。"""
    return float(np.mean([f(h) for h in outcomes(known)]))


def x3_alt(h):
    """拓展 1：24/方块数改成“没有方块时付 24”，也就是 24 / max(方块数, 1)。"""
    return 24 / max(sum(s == "♦" for v, s in h), 1)


def last_card_hedges(log):
    """拓展 2：最后一张牌之前，颜色、大小两注的几种取法。只剩一张，合约盈亏完全由这张牌决定。
    赌红 s_r：红 +s_r、黑 −s_r；赌大 s_b 同理。返回 {名字: (s_r, s_b, 合计的期望, 合计的标准差)}。"""
    by = log[3]["split"]["按牌"]
    cards = list(by)
    x = np.array([by[c] for c in cards])
    red = np.array([1.0 if c[1] in RED else -1.0 for c in cards])
    big = np.array([1.0 if c[0] >= 6 else -1.0 for c in cards])

    def res(sr, sb):
        t = x + sr * red + sb * big
        return (sr, sb, t.mean(), t.std())

    out = {"不下": res(0, 0)}
    sr = (x[red < 0].mean() - x[red > 0].mean()) / 2                      # 只管颜色
    out["只下颜色"] = res(sr, 0)
    out["颜色和大小分别按公式"] = res(log[3]["bet_color"], log[3]["bet_size"])
    y = x + sr * red                                                       # 颜色对冲以后，再看大小
    out["先颜色、再按剩下的看大小"] = res(sr, (y[big < 0].mean() - y[big > 0].mean()) / 2)
    A = np.column_stack([np.ones(len(x)), red, big])
    a, b, c = np.linalg.lstsq(A, x, rcond=None)[0]                         # 最小二乘：x ≈ a + b·red + c·big
    out["两注一起最小方差"] = res(-b, -c)
    return out
