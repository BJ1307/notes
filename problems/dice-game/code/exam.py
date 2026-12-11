# 考场版：四问共用“排序 + 二分数赢面”；比较一律用整数，不用浮点的 0.5
from bisect import bisect_left


def wins(a, sorted_b):                       # a 的每个面赢 b 的面数之和（严格大于）
    return sum(bisect_left(sorted_b, x) for x in a)


def win_probability(a, b):                   # 第一问：O((n + m) log m)
    return wins(a, sorted(b)) / (len(a) * len(b))


def sign(s, i, j):                           # P(i 赢 j) 和 1/2 比：+1、0、−1
    d = 2 * wins(s[i], s[j]) - len(s[i]) * len(s[j])
    return (d > 0) - (d < 0)


def alice_has_advantage(dice):               # 第二问：O(k) 次比较
    s = [sorted(d) for d in dice]
    c = 0
    for j in range(1, len(s)):               # 擂台：c 赢不了 j，就换 j 当擂主
        if sign(s, c, j) <= 0:
            c = j
    return all(sign(s, c, j) > 0 for j in range(len(s)) if j != c)


def alice_win_probability(dice):             # 第三问：先手取最大，后手取最小
    s = [sorted(d) for d in dice]
    p = lambda i, j: wins(s[i], s[j]) / (len(s[i]) * len(s[j]))
    return max(min(p(i, j) for j in range(len(s)) if j != i) for i in range(len(s)))


def winner(dice):                            # 第四问：只看谁占优
    s = [sorted(d) for d in dice]
    best = max(min(sign(s, i, j) for j in range(len(s)) if j != i) for i in range(len(s)))
    return ["Bob", "Tie", "Alice"][best + 1]
