"""在线轮盘的奖金和流水要求：存 1000、送 200，起始 1200；累计下注额到 2000 才能取钱；中途输光什么都拿不到。

游戏 1：红或黑，赢的概率 9/20，赔 1:1（每下 1 块期望 −0.10）。
游戏 2：单个号码，赢的概率 1/20，赔 16.5:1（每下 1 块期望 −0.125）。

这个文件只用来核对手算：
- edge、bold_value、small_bets_value 是手算公式；
- solve 是动态规划：把金额离散成 unit 的整数倍，试遍所有下注方式，求期望取出额的最大值。
  用到一个手算能证明的事实：钱 x 不少于剩下的流水 d 时，最优就是小注下完，值 = x − e·d。
"""
import numpy as np

GAMES = {1: (9 / 20, 1.0), 2: (1 / 20, 16.5)}       # 游戏编号 -> (赢的概率, 赔率)
START, REQ = 1200, 2000


def edge(game):
    p, k = GAMES[game]
    return 1 - p * (1 + k)                           # 每下 1 块的期望损失


def small_bets_value(game, start=START, req=REQ):
    """一直下小注、不会输光：期望取出 start − e × req。"""
    return start - edge(game) * req


def bold_value(game, start=START, req=REQ, grind_game=None):
    """第一把把 start 全押在 game 上；赢了以后用 grind_game（默认同一个游戏）的小注把剩下的流水下完。"""
    p, k = GAMES[game]
    g = grind_game or game
    after = start * (1 + k)                          # 赢了以后手里的钱
    rest = max(req - start, 0)                       # 还差的流水
    return p * (after - edge(g) * rest)


def solve(games=(1,), start=START, req=REQ, unit=10, cap=None):
    """动态规划。状态 (d, h)：d = 还差多少流水（以 unit 计），h = 手里的钱的 2 倍（以 unit 计，
    这样赔 16.5 倍时也是整数）。每一步选一个游戏和金额 b（1 ≤ b ≤ 手里的钱，且 b ≤ cap）。
    返回 (最优期望取出额, {第一注金额: 第一注押它、之后最优时的期望})，第一注取最优游戏。"""
    R = int(round(req / unit))
    W0 = int(round(start / unit))
    bmax = None if cap is None else int(cap // unit)
    e_min = min(edge(g) for g in games)
    gains = [(GAMES[g][0], int(round(2 * GAMES[g][1]))) for g in games]   # (赢的概率, 赢了 h 增加 gain·b)
    V = np.zeros((R + 1, 2 * R + 1))                 # V[d, h]，只存 h < 2d 的状态

    def val(d, h):                                   # d、h 是同样长度的数组
        out = np.empty(len(d))
        done = d <= 0
        out[done] = h[done] / 2 * unit               # 流水够了：取出全部
        rich = (~done) & (h >= 2 * d)
        out[rich] = (h[rich] / 2 - e_min * d[rich]) * unit   # 钱够付剩下的流水：小注下完
        rest = (~done) & (~rich)
        out[rest] = V[d[rest], h[rest]]              # h = 0 时 V = 0（输光）
        return out

    def best(d, h, return_curve=False):
        top = h // 2 if bmax is None else min(h // 2, bmax)
        b = np.arange(1, top + 1)
        if len(b) == 0:
            return (0.0, {}) if return_curve else 0.0
        vals = []
        for p, gain in gains:
            vals.append(p * val(d - b, h + gain * b) + (1 - p) * val(d - b, h - 2 * b))
        v = np.max(vals, axis=0)
        if return_curve:
            return float(v.max()), {int(bi) * unit: float(vi) for bi, vi in zip(b, v)}
        return float(v.max())

    for d in range(1, R + 1):
        for h in range(1, min(2 * d, 2 * R + 1)):
            V[d, h] = best(d, h)
    h0 = 2 * W0
    if h0 >= 2 * R:
        return (W0 - e_min * R) * unit, {}
    return best(R, h0, return_curve=True)


def first_bet_alternatives():
    """手算对照：红黑第一把只押 600。输了再把剩下 600 全押；赢了用小注下完。"""
    p, e = 0.45, 0.10
    win_first = 1800 - e * 1400                      # 1800 块，还差 1400 流水
    lose_then_win = 1200 - e * 800                   # 输 600 再赢 600：1200 块，还差 800
    return p * win_first + (1 - p) * p * lose_then_win
