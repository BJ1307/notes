"""两盒巧克力（Nim 的两堆情形）：暴力求出每个局面的输赢，核对"两盒相等就输"；多盒时的异或规则；"吃最后一块的人输"的变体。只用来核对页面。"""
from functools import lru_cache, reduce
from itertools import product
from operator import xor

import choco_exam as E


@lru_cache(maxsize=None)
def wins(state, misere=False):
    """state 是各盒的块数（排好序的元组）。轮到的人是否必胜。正常规则：吃最后一块的人赢；misere=True：吃最后一块的人输。"""
    if sum(state) == 0:
        # 正常规则：上一个人吃了最后一块，轮到的人输；misère：上一个人吃了最后一块就输了，轮到的人赢
        return misere
    for i, h in enumerate(state):
        for take in range(1, h + 1):
            nxt = tuple(sorted(state[:i] + (h - take,) + state[i + 1:]))
            if not wins(nxt, misere):
                return True
    return False


def check_two_boxes(N=30):
    """m, n ≤ N：先手必胜 ⇔ m ≠ n；而且考场代码给出的那一步确实把对手放进必败局面。"""
    ok = True
    for m, n in product(range(N + 1), repeat=2):
        w = wins(tuple(sorted((m, n))))
        ok &= (w == (m != n))
        mv = E.winning_move(m, n)
        if mv is not None:
            box, take = mv
            s = [m, n]
            s[box] -= take
            ok &= (take >= 1) and not wins(tuple(sorted(s)))
    return ok


def check_xor(maxh=6, k=3):
    """k 盒、每盒不超过 maxh：先手必胜 ⇔ 各盒块数的异或不为 0（Bouton 定理）。"""
    return all(wins(tuple(sorted(s))) == (reduce(xor, s) != 0) for s in product(range(maxh + 1), repeat=k))


def misere_two_boxes(N=12):
    """吃最后一块的人输：两盒时先手必败的局面。"""
    return sorted((m, n) for m, n in product(range(N + 1), repeat=2) if m <= n and not wins(tuple(sorted((m, n))), True))


def mirror_game(m, n, opponent_moves):
    """先手在 m ≠ n 时先补齐，之后对手在哪盒吃多少，先手就在另一盒吃同样多。返回最后谁吃了最后一块（0 = 先手）。"""
    s = [m, n]
    box, take = E.winning_move(m, n)
    s[box] -= take
    last = 0
    for b in opponent_moves:
        if s[0] == s[1] == 0:
            break
        b = b if s[b] > 0 else 1 - b
        t = max(1, s[b] // 2)
        s[b] -= t
        last = 1
        if s[0] == s[1] == 0:
            break
        s[1 - b] -= t
        last = 0
    return last, s
