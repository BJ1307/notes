"""教皇选举：投票直到有人拿到三分之二。只用来核对页面里的手算。"""
from fractions import Fraction as F
from math import comb, sqrt, erfc, exp, pi


def big_p(n=133, need=89):
    """两名候选人、每人随机投：某一方至少 need 票的概率（精确）。"""
    tail = sum(comb(n, k) for k in range(need, n + 1))
    return F(2 * tail, 2 ** n)


def normal_p(n=133, need=89, cc=True):
    mu, sd = n / 2, sqrt(n / 4)
    z = ((need - 0.5 if cc else need) - mu) / sd
    return 2 * 0.5 * erfc(z / sqrt(2)), z


def mills(z):
    """单边尾巴 φ(z)/z × (1 − 1/z²)。"""
    return exp(-z * z / 2) / sqrt(2 * pi) / z * (1 - 1 / z ** 2)


def expected_days(p, first=1, per_day=4):
    """第一天 first 次、之后每天 per_day 次，每次独立成功概率 p：期望天数。"""
    q1 = 1 - (1 - p) ** first
    q = 1 - (1 - p) ** per_day
    return 1 + (1 - q1) / q


def small_win(n=10, cands=3):
    """候选人投自己，其余 n − cands 人在 cands 人里随机投；需要 ⌈2n/3⌉ 票。"""
    need = -(-2 * n // 3)
    m = n - cands
    tot = 0
    # 枚举随机票的分配
    def rec(i, left, counts):
        nonlocal tot
        if i == cands - 1:
            c = counts + [left]
            if any(1 + x >= need for x in c):
                ways = 1
                rem = m
                for x in c:
                    ways *= comb(rem, x); rem -= x
                tot += ways
            return
        for x in range(left + 1):
            rec(i + 1, left - x, counts + [x])
    rec(0, m, [])
    return F(tot, cands ** m)


def elimination_chain():
    """3 人时：有人得 ≤ 1 票（只有自己那票）就出局，出局者变成随机投票人。返回 (赢, 出局一人, 不变, E3, E2)。"""
    m = 7
    win = elim = 0
    for a in range(m + 1):
        for b in range(m + 1 - a):
            c = m - a - b
            ways = comb(m, a) * comb(m - a, b)
            if max(a, b, c) >= 6:
                win += ways
            elif min(a, b, c) == 0:
                elim += ways
    tot = 3 ** m
    w3, e3 = F(win, tot), F(elim, tot)
    w2 = F(2 * sum(comb(8, k) for k in range(6, 9)), 2 ** 8)
    E2 = 1 / w2
    E3 = (1 + e3 * E2) / (w3 + e3)
    return w3, e3, 1 - w3 - e3, E3, E2, w2


def elimination_days(first=1, per_day=4, horizon=4000):
    """把投票次数换成天数（第一天 first 次，之后每天 per_day 次）。"""
    w3, e3, s3, _, _, w2 = elimination_chain()
    p3, p2 = 1.0, 0.0          # 处在 3 人 / 2 人状态的概率
    done = [0.0]
    for t in range(1, horizon + 1):
        nw = p3 * float(w3) + p2 * float(w2)
        p3, p2 = p3 * float(s3), p3 * float(e3) + p2 * (1 - float(w2))
        done.append(done[-1] + nw)
    # 第 t 次投票在第几天
    def day(t):
        return 1 if t <= first else 1 + -(-(t - first) // per_day)
    return sum((done[t] - done[t - 1]) * day(t) for t in range(1, horizon + 1))
