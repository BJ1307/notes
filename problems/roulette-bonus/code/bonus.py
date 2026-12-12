"""在线轮盘的奖金和流水要求：存 1000、送 200，起始 1200；累计下注额到 2000 才能取钱；中途输光什么都拿不到。

游戏 1：红或黑，赢的概率 9/20，赔 1:1（每下 1 块期望 −0.10）。
游戏 2：单个号码，赢的概率 1/20，赔 16.5:1（每下 1 块期望 −0.125）。

关键恒等式（可选停时定理）：每下 1 块，期望损失 e（游戏 1 是 0.10，游戏 2 是 0.125），所以
    E[最后取出的钱] = 1200 − e × E[累计下注额 W]。
一直不输光时 W = 2000，取出的期望是 1200 − 2000e；输光的路径上 W ≥ 1200，而且越早输光，W 越小。
"""
from functools import lru_cache

GAMES = {1: (9 / 20, 1.0), 2: (1 / 20, 16.5)}       # (赢的概率, 赔率)
START, REQ = 1200, 2000


def edge(game):
    p, k = GAMES[game]
    return 1 - (p * (1 + k))                         # 每下 1 块的期望损失


def bold_value(game, start=START, req=REQ):
    """先把全部 1200 押上；赢了以后剩下的流水要求用小注慢慢下完（不会再输光）。返回期望取出的钱和各部分。"""
    p, k = GAMES[game]
    e = edge(game)
    after = start * (1 + k)                          # 赢了以后的钱
    rest = max(req - start, 0)
    value = p * (after - e * rest)
    return value, dict(p_win=p, after=after, rest=rest, cost_rest=e * rest, EW=(1 - p) * start + p * req)


def dp(game, unit=50, start=START, req=REQ, wmax=None):
    """离散化成 unit 的整数倍，精确求最优的期望取出额（只允许押 unit 的整数倍）。
    状态 (钱 w, 已下注 s)；s ≥ req 时取钱；w = 0 时输光。返回 (最优值, 第一注)。"""
    p, k = GAMES[game]
    W0, R = start // unit, req // unit
    kk = round(k * 2)                                # 赔率乘 2 以后是整数（16.5 → 33）；赢了钱增加 b·k = b·kk/2
    assert abs(kk / 2 - k) < 1e-12
    wmax = wmax or W0 * (1 + int(k) + 1) * 2

    @lru_cache(maxsize=None)
    def V(w2, s):                                    # w2 = 钱的 2 倍（以 unit 计），这样 16.5 倍的赢钱也是整数
        if s >= R:
            return w2 / 2 * unit
        if w2 <= 0:
            return 0.0
        best = 0.0
        for b in range(1, w2 // 2 + 1):              # 押 b 个 unit
            v = p * V(min(w2 + b * kk, wmax * 2), s + b) + (1 - p) * V(w2 - 2 * b, s + b)
            if v > best:
                best = v
        return best

    val = V(2 * W0, 0)
    after_first = {b * unit: p * V(2 * W0 + b * kk, b) + (1 - p) * V(2 * W0 - 2 * b, b) for b in range(1, W0 + 1)}
    first = max(after_first, key=after_first.get)
    return val, first, after_first


def no_bonus_value(game, start=1000, req=2000):
    """对照：没有奖金（起始 1000），同样的流水要求和输光规则。"""
    return dp(game, unit=50, start=start, req=req)[0]


def small_bets_value(game, start=START, req=REQ):
    """一直下很小的注、不会输光：E = start − e × req。"""
    return start - edge(game) * req
