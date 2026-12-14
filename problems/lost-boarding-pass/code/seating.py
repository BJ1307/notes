"""喝醉的第一位乘客：n 个座位、n 位乘客，第 1 位随便坐，之后每位乘客自己的座位空着就坐自己的，
被占了就在空座里随便挑一个。问最后一位坐到自己座位的概率。

exact_probs(n)          精确分布（分数），返回每位乘客坐到自己座位的概率，O(n^2)
formula(n, k)           闭式解：第 1 位 1/n，第 k 位（k >= 2）(n-k+1)/(n-k+2)
recursion(n)            按"第 1 位坐在哪"递推 P_n，验证 P_n = 1/2
simulate(n, trials, rng) 直接模拟，返回最后一位坐对的比例
brute_probs(n, k_lost)  小 n 时把所有分支完整展开（前 k_lost 位都随便坐），用来验证推广公式
last_ok_smallest_rule(n) 变体：被挤掉的人总挑号码最小的空座
"""
import random
from fractions import Fraction


def exact_probs(n, first_avoids_own=False):
    """状态 g：第 i 位登机前，{1, i, ..., n} 里唯一被占的那个座位（g = 1 表示已经"归位"）。
    第 i 位坐不到自己的座位，当且仅当 g == i；这时他在空座 {1, i+1, ..., n} 里均匀地挑一个，g 变成他挑的那个。
    返回列表 p，p[k] = 第 k 位坐到自己座位的概率（k = 1..n，p[0] 不用）。"""
    dist = [Fraction(0)] * (n + 1)                     # dist[g] = P(状态为 g)
    if first_avoids_own:                               # 变体：第 1 位一定不坐自己的
        for g in range(2, n + 1): dist[g] = Fraction(1, n - 1)
    else:                                              # 第 1 位在 n 个座位里均匀挑
        for g in range(1, n + 1): dist[g] = Fraction(1, n)
    p = [None, dist[1]]                                # 第 1 位坐对 = 他挑中了座位 1
    for i in range(2, n + 1):
        bumped = dist[i]                               # 第 i 位的座位被占了的概率
        p.append(1 - bumped)
        dist[i] = Fraction(0)
        choices = [1] + list(range(i + 1, n + 1))      # 被挤掉时能挑的空座
        for g in choices:
            dist[g] += bumped / len(choices)
    return p


def formula(n, k):
    return Fraction(1, n) if k == 1 else Fraction(n - k + 1, n - k + 2)


def recursion(n):
    """P_m = 最后一位坐对的概率（m 个座位）。第 1 位坐座位 1：概率 1/m，最后一位一定坐对；
    坐座位 m：概率 1/m，一定坐错；坐座位 j（2 <= j <= m-1）：2..j-1 都坐对，第 j 位变成新的"醉汉"，
    剩下的座位是 {1, j+1, ..., m}，共 m-j+1 个，座位 1 扮演他自己的座位，问题变成 P_{m-j+1}。"""
    P = {1: Fraction(1), 2: Fraction(1, 2)}
    for m in range(3, n + 1):
        P[m] = Fraction(1, m) + sum(P[m - j + 1] for j in range(2, m)) / m
    return P[n]


def brute_probs(n, k_lost=1):
    """前 k_lost 位乘客都在空座里均匀乱坐，之后的照常。返回每位乘客坐对的精确概率（只适合 n <= 8）。"""
    probs = [Fraction(0)] * (n + 1)

    def go(i, free, prob, ok):
        if i > n:
            for k in ok: probs[k] += prob
            return
        if i > k_lost and i in free:
            go(i + 1, free - {i}, prob, ok + [i]); return
        for s in sorted(free):
            go(i + 1, free - {s}, prob / len(free), ok + ([i] if s == i else []))
    go(1, frozenset(range(1, n + 1)), Fraction(1), [])
    return probs


def last_ok_smallest_rule(n):
    """变体：被挤掉的人总挑号码最小的空座。枚举第 1 位坐哪，返回最后一位坐对的精确概率。"""
    ok = Fraction(0)
    for first in range(1, n + 1):
        free = set(range(1, n + 1)) - {first}
        for i in range(2, n):
            free.discard(i) if i in free else free.discard(min(free))
        ok += Fraction(1, n) * (free == {n})
    return ok


def simulate(n, trials, rng=None, first_avoids_own=False, k_lost=1):
    rng = rng or random.Random()
    ok = 0
    for _ in range(trials):
        free = list(range(1, n + 1))                   # 空座列表；pos[s] = 座位 s 在 free 里的下标
        pos = {s: s - 1 for s in free}

        def take(s):                                   # O(1) 删掉座位 s：和最后一个交换再弹出
            k = pos.pop(s); last = free.pop()
            if last != s:
                free[k] = last; pos[last] = k

        if first_avoids_own:
            s = rng.choice(free[1:])
        else:
            s = rng.choice(free)
        take(s)
        for i in range(2, n):                          # 第 2 位到第 n-1 位
            if i > k_lost and i in pos: take(i)        # 不是乱坐的人，而且自己的座位空着
            else: take(rng.choice(free))               # 被占了（或本来就乱坐）：在空座里随便挑
        ok += free[0] == n                             # 只剩一个座位：是不是最后一位自己的
    return ok / trials


if __name__ == "__main__":
    p = exact_probs(100)
    print("最后一位：", p[100], "  第 99 位：", p[99], "  第 2 位：", p[2])
    print("递推 P_100 =", recursion(100), "  模拟：", simulate(100, 20000, random.Random(0)))
