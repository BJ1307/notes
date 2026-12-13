"""红蓝翻牌的最优停止：R 张红、B 张蓝洗乱，一张张翻（不放回），随时可以停。
翻到蓝 +1 分；翻到红游戏结束。两种结算：
  rule="flip"：红牌让当前分数 k 变成 −k（题目“收益变为负分”的字面意思，本页主版本）；
  rule="zero"：红牌让分数清零（最常见的面试版本）。
状态 (r, b, k)：还剩 r 张红、b 张蓝，当前 k 分。"""
from functools import lru_cache
from math import ceil


def red_payoff(k, rule):
    return -k if rule == "flip" else 0


def value(R, B, rule="flip"):
    """动态规划：最优期望收益。V(r,b,k) = max(停 = k, 翻 = 蓝的概率·V(r,b−1,k+1) + 红的概率·红牌结算)。"""
    @lru_cache(maxsize=None)
    def V(r, b, k):
        if b == 0:                                      # 只剩红牌：翻一定是红，不如停
            return max(k, red_payoff(k, rule)) if r else k
        n = r + b
        draw = b / n * V(r, b - 1, k + 1) + r / n * red_payoff(k, rule)
        return max(k, draw)
    return V(R, B, 0)


def policy(R, B, rule="flip"):
    """从开始一直翻到蓝时，在第几分停下（最优策略里第一次选择“停”的分数）。"""
    k = 0
    for b in range(B, -1, -1):                          # 已经翻出 B − b 张蓝，k = B − b
        k = B - b
        if b == 0:
            return k
        # 只看一步：再翻一次再停 比 现在停 多的期望，乘以 (R + b) 后是整数：
        # flip：b(k+1) − Rk − (R+b)k = b − 2Rk；zero：b(k+1) − (R+b)k = b − Rk
        gain = b - 2 * R * k if rule == "flip" else b - R * k
        if gain <= 0:                                   # 相等时停不停都一样，取停
            return k
    return B


def threshold(R, B, rule="flip"):
    """公式：flip 规则在 k ≥ B/(2R+1) 时停；zero 规则在 k ≥ B/(R+1) 时停。"""
    if R == 0:
        return B
    return min(B, ceil(B / (2 * R + 1))) if rule == "flip" else min(B, ceil(B / (R + 1)))


def ev_fixed(R, B, kstar, rule="flip"):
    """固定策略“翻到 kstar 张蓝就停（中途遇红结束）”的期望收益。"""
    ev, p_blue = 0.0, 1.0                               # p_blue：前 j 张都是蓝的概率
    for j in range(kstar):
        n = R + B - j
        ev += p_blue * R / n * red_payoff(j, rule)      # 前 j 张蓝，第 j+1 张是红
        p_blue *= (B - j) / n
    return ev + p_blue * kstar


def continuing(R, B):
    """另一种常见题：红牌 −1 但游戏继续，随时可停。W(r,b) = max(0, 蓝·(1+W(r,b−1)) + 红·(−1+W(r−1,b)))。"""
    @lru_cache(maxsize=None)
    def W(r, b):
        if r + b == 0:
            return 0.0
        n = r + b
        go = (b / n * (1 + W(r, b - 1)) if b else 0) + (r / n * (-1 + W(r - 1, b)) if r else 0)
        return max(0.0, go)
    return W(R, B)


def with_replacement_threshold(p, rule="flip"):
    """放回（每张蓝的概率 p）：flip 规则 k < p/(2(1−p)) 时翻；zero 规则 k < p/(1−p) 时翻。"""
    return p / (2 * (1 - p)) if rule == "flip" else p / (1 - p)


def flip_continue(B):
    """1 张红、B 张蓝（另一份面经的第 14 题）：红牌把当前分数 k 变成 −k，但游戏继续（之后的蓝照样 +1），随时可停。
    翻到红以后只剩蓝，一直翻到底：最后 −k + (B − k) = B − 2k。翻到红之前：W(k) = max(k, 蓝·W(k+1) + 红·(B − 2k))。"""
    from fractions import Fraction as Fr

    @lru_cache(maxsize=None)
    def W(k):
        if k == B:
            return Fr(B)                              # 只剩红：停
        n = B - k + 1                                 # 剩下的牌：B − k 张蓝、1 张红
        go = Fr(B - k, n) * W(k + 1) + Fr(1, n) * (B - 2 * k)
        return max(Fr(k), go)
    stop_at = min(k for k in range(B + 1) if W(k) == k)   # 第一次“停”不比“翻”差的分数
    return W(0), stop_at
