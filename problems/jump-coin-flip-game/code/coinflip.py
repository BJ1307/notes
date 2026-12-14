"""第 364 题：n 枚硬币排成一行、开始全是正面；每次选一枚正面、且它右边（含自己）至少有 k 枚的硬币，
把从它开始的连续 k 枚全部翻面；轮流走，不能走的人输。"""
from functools import lru_cache

import numpy as np


def legal_moves(state, n, k):
    """state 是长度 n 的元组，1 是正面，位置 0 是最左边。可选的位置 p 满足 p + k <= n 且 state[p] == 1。"""
    return [p for p in range(n - k + 1) if state[p] == 1]


def apply(state, p, k):
    s = list(state)
    for q in range(p, p + k):
        s[q] ^= 1
    return tuple(s)


def first_player_wins(n, k):
    @lru_cache(maxsize=None)
    def win(state):
        return any(not win(apply(state, p, k)) for p in legal_moves(state, n, k))
    return win(tuple([1] * n))


def parity_prediction(n, k):
    """先手赢当且仅当 n // k 是奇数。"""
    return (n // k) % 2 == 1


def special_class(n, k):
    """和位置 n - k 同余（模 k）的位置（0 起算）：它们都在“能被选中”的范围里，而且任何一次翻面恰好碰到其中一枚。"""
    r = (n - k) % k
    return [q for q in range(n) if q % k == r]


def random_play(n, k, seed=0, max_moves=10_000_000):
    """随机走到底，返回总步数；同时检查每一步恰好翻动特殊类里的一枚。"""
    rng = np.random.default_rng(seed)
    state = np.ones(n, dtype=np.int8)
    cls = np.zeros(n, dtype=bool); cls[special_class(n, k)] = True
    moves = 0
    heads = np.flatnonzero(state[: n - k + 1])
    while heads.size and moves < max_moves:
        p = int(rng.choice(heads))
        assert cls[p:p + k].sum() == 1
        state[p:p + k] ^= 1
        moves += 1
        heads = np.flatnonzero(state[: n - k + 1])
    return moves


def binary_value(state):
    """把正面当 1、左边当高位读成二进制数；每一步都让它严格变小，所以游戏一定结束。"""
    return int("".join(map(str, state)), 2)
