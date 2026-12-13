"""两轮掷骰子比大小：你和对手各掷一次，大的赢这一轮；两轮里赢得多的赢整局。只用来核对页面里的手算。"""
from fractions import Fraction as F
from itertools import combinations_with_replacement, permutations

STD = (1, 2, 3, 4, 5, 6)


def round_probs(you, opp):
    """一轮的 (赢, 平, 输) 概率。you、opp 是六个面的元组。"""
    w = d = l = 0
    for a in you:
        for b in opp:
            w += a > b; d += a == b; l += a < b
    return F(w, 36), F(d, 36), F(l, 36)


def game_win(you, opp):
    """两轮独立：赢赢、赢平、平赢算你赢整局。"""
    w, d, _ = round_probs(you, opp)
    return w * w + 2 * w * d


def all_dice():
    """面在 1 到 6 之间、六个面之和为 21 的所有骰子（作为多重集合）。"""
    return [c for c in combinations_with_replacement(range(1, 7), 6) if sum(c) == 21]


def best_against(opp):
    vals = {d: game_win(d, opp) for d in all_dice()}
    best = max(vals.values())
    return best, [d for d, v in vals.items() if v == best]


def same_die_win(die):
    """两人用同一颗骰子：你赢整局的概率。"""
    return game_win(die, die)


def tie_prob(die):
    return round_probs(die, die)[1]


def best_pair():
    """你给自己挑一颗、也给对手挑一颗：你赢整局的最大概率。"""
    ds = all_dice()
    best, arg = F(-1), []
    for a in ds:
        for b in ds:
            v = game_win(a, b)
            if v > best:
                best, arg = v, [(a, b)]
            elif v == best:
                arg.append((a, b))
    return best, arg


def cards_vs_die():
    """你从 1 到 6 的六张牌里不放回地抽两张，对手掷两次标准骰子。"""
    tot = F(0)
    pairs = list(permutations(STD, 2))
    for x1, x2 in pairs:
        w1, d1 = F(x1 - 1, 6), F(1, 6)
        w2, d2 = F(x2 - 1, 6), F(1, 6)
        tot += w1 * w2 + w1 * d2 + d1 * w2
    return tot / len(pairs)
