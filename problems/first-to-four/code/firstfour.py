"""先到 4 次（第 159 题）：一直抛硬币，先出现 4 个正面你赢，先出现 4 个反面对手赢。
纸笔结论：正好 7 次结束 ⇔ 前 6 次是 3 正 3 反，概率 C(6,3)/2⁶ = 5/16；偏一点（p = 1/2 + δ）时是 20(1/4 − δ²)³，只按 δ² 变小；
已知第 1 次是正面、第 6 次结束，你赢的概率 C(4,2)/(C(4,2) + C(4,1)) = 3/5。代码只用来核对。"""
from fractions import Fraction as F
from itertools import product
from math import comb


def length_dist(p=F(1, 2), w=4):
    """比赛长度的分布：在第 L 次结束 ⇔ 第 L 次让某一方到 w，且之前那一方有 w−1 次、另一方有 L − w 次。"""
    q = 1 - p
    return {L: comb(L - 1, w - 1) * (p ** w * q ** (L - w) + q ** w * p ** (L - w)) for L in range(w, 2 * w)}


def p_last(p=F(1, 2), w=4):
    """打满 2w − 1 次 ⇔ 前 2w − 2 次各 w − 1 次。"""
    return comb(2 * w - 2, w - 1) * (p * (1 - p)) ** (w - 1)


def p_win_given(p=F(1, 2)):
    """已知第 1 次正面、第 6 次结束，你（正面）赢的概率：6 p⁴q² / (6 p⁴q² + 4 p²q⁴) = 3p²/(3p² + 2q²)。"""
    q = 1 - p
    return 3 * p * p / (3 * p * p + 2 * q * q)


def brute(w=4):
    """把所有长度 2w − 1 的序列列出来（之后的抛掷不影响），直接数。返回 P(长度 = 7) 和条件概率。"""
    n = 2 * w - 1
    last = cond_win = cond_all = 0
    for seq in product("HT", repeat=n):
        h = t = 0
        end = None
        for i, x in enumerate(seq):
            h += x == "H"; t += x == "T"
            if h == w or t == w:
                end = (i + 1, "H" if h == w else "T")
                break
        if end[0] == n:
            last += 1
        if seq[0] == "H" and end[0] == 6:
            cond_all += 1
            cond_win += end[1] == "H"
    return F(last, 2 ** n), F(cond_win, cond_all)


# ---------- 拓展 ----------

def mean_length_formula(p=F(1, 2)):
    """拓展 1：E[L] = 4 + 4s + 8s² + 20s³，s = pq。"""
    s = p * (1 - p)
    return 4 + 4 * s + 8 * s ** 2 + 20 * s ** 3


def win_given_first_head(p=F(1, 2)):
    """第 1 次正面后你赢的总概率：之后 6 次里至少 3 个正面（把比赛抛满不影响胜负）。"""
    q = 1 - p
    return sum(comb(6, k) * p ** k * q ** (6 - k) for k in range(3, 7))
