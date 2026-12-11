# 考场版：手推出门槛和期望以后，用这两段代码验证
import random

import numpy as np


def play(t, rule="zero"):
    """按门槛 t 玩一局 U(0,1) 的游戏：x ≥ t 就拿走，否则重抽。"""
    x = random.random()
    while x < t:
        y = random.random()
        if y <= x:                                        # 抽小了：结束
            return {"zero": 0.0, "new": y, "keep": x}[rule]
        x = y                                             # 抽大了：继续选
    return x


def solve(xs, ps, rule="zero"):
    """任意离散分布（xs 升序）：逆推每个 x 的最优期望 V(x)，返回 V 和整局期望。"""
    xs, ps = np.asarray(xs, float), np.asarray(ps, float)
    end = {"zero": 0 * xs, "new": np.cumsum(ps * xs), "keep": np.cumsum(ps) * xs}[rule]
    V = xs.copy()
    while True:
        C = end + np.r_[np.cumsum((ps * V)[::-1])[::-1][1:], 0]   # 抽小结束 + 抽大接着玩
        W = np.maximum(xs, C)                                     # 拿走和重抽取大的
        if np.abs(W - V).max() < 1e-12:
            return W, float(ps @ W)
        V = W
