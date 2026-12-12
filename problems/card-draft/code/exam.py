"""考场版：第 1 问的公式和快速模拟；第 2 问的基准；第 3、4 问的决定和盈亏估计。"""
from math import comb

import numpy as np


def e_max3(n_le, total):
    """n_le[k] = 数值不超过 k 的牌有几张（k = 0..4）。E[max] = Σ_k P(max > k)。"""
    return sum(1 - comb(n, 3) / comb(total, 3) for n in n_le)


q1 = 5 * e_max3([0, 3, 6, 9, 12], 15)            # 5 轮各留最大：150/7 ≈ 21.43
q2_base = 8 * e_max3([9, 12, 15, 18, 21], 24)     # 技能卡算 0 分时：≈ 28.52


def simulate_q1(games=200_000, seed=0):
    rng = np.random.default_rng(seed)
    deck = np.repeat(np.arange(1, 6), 3)              # 15 张牌的数字
    x = rng.permuted(np.tile(deck, (games, 1)), axis=1)
    return x.reshape(games, 5, 3).max(axis=2).sum(axis=1)


def trades(p, n=10, bid=3, ask=4, margin=0.3):
    """p：每张牌被留下的概率（模拟或估计）。期望次数高于卖价就买，低于买价就卖。"""
    e = n * np.asarray(p)
    side = np.where(e > ask + margin, 1, np.where(e < bid - margin, -1, 0))
    edge = np.where(side == 1, e - ask, np.where(side == -1, bid - e, 0.0))
    var = np.where(side != 0, n * np.asarray(p) * (1 - np.asarray(p)), 0.0)
    return side, edge.sum(), np.sqrt(var.sum())      # 方向、总盈亏的期望、标准差（忽略牌之间的相关）
