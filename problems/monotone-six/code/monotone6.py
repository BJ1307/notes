"""六个球组成单调序列（第 213 题）：从 1–30 里不放回抽 6 个，按抽出顺序排。严格递增或严格递减就赢 150，否则输 1。
纸笔结论：6 个不同的数，抽出顺序在 6! = 720 种排列里等可能（1–30 是多少无关紧要）。赢的排列只有 2 种：
P = 1/360，净期望 (150·2 − 718)/720 = −209/360 ≈ −0.58，不玩；公平奖金 359。
追问：再加“最多交换一对位置就能变成严格递增”：1 + C(6, 2) = 16 种，加上递减共 17 种，公平奖金 703/17 ≈ 41.35。
代码只用来核对。"""
from fractions import Fraction as F
from itertools import combinations, permutations
from math import comb, factorial
import random


def is_inc(p):
    return all(p[i] < p[i + 1] for i in range(len(p) - 1))


def is_dec(p):
    return all(p[i] > p[i + 1] for i in range(len(p) - 1))


def one_swap_to_inc(p, adjacent=False):
    """最多交换一对位置（adjacent=True 时只允许相邻两个）就严格递增。"""
    if is_inc(p):
        return True
    n = len(p)
    pairs = [(i, i + 1) for i in range(n - 1)] if adjacent else combinations(range(n), 2)
    for i, j in pairs:
        q = list(p); q[i], q[j] = q[j], q[i]
        if is_inc(q):
            return True
    return False


def count_wins(n=6, swap=False, adjacent=False):
    wins = 0
    for p in permutations(range(n)):
        if is_inc(p) or is_dec(p) or (swap and one_swap_to_inc(p, adjacent)):
            wins += 1
    return wins


def fair_prize(wins, n=6, lose=1):
    """公平奖金 X：wins·X = (n! − wins)·lose。"""
    return F(factorial(n) - wins, wins) * lose


def ev(prize, wins, n=6):
    N = factorial(n)
    return F(prize * wins - (N - wins), N)


def simulate(trials=400000, seed=1, swap=False):
    """真的从 1–30 里抽 6 个（核对“30 无关”）。"""
    rng = random.Random(seed)
    hit = 0
    for _ in range(trials):
        s = rng.sample(range(1, 31), 6)
        hit += is_inc(s) or is_dec(s) or (swap and one_swap_to_inc(s))
    return hit / trials


# ---------- 拓展 ----------

def cayley(p):
    """最少交换几次能排成递增 = n − 圈数。"""
    n = len(p); seen = [False] * n; cycles = 0
    order = sorted(range(n), key=lambda i: p[i])         # 先把值换成名次
    rank = [0] * n
    for r, i in enumerate(order):
        rank[i] = r
    for s in range(n):
        if not seen[s]:
            cycles += 1
            j = s
            while not seen[j]:
                seen[j] = True
                j = rank[j]
    return n - cycles


def swaps_table(n=6):
    """拓展 1：恰好需要 k 次交换才能排成递增的排列个数（k = 0, 1, …, n − 1）。"""
    cnt = [0] * n
    for p in permutations(range(n)):
        cnt[cayley(p)] += 1
    return cnt


def stirling1(n):
    """无符号第一类 Stirling 数 c(n, j)：n 个元素恰好 j 个圈的排列数。递推 c(n, j) = c(n−1, j−1) + (n−1) c(n−1, j)。"""
    c = [[0] * (n + 1) for _ in range(n + 1)]
    c[0][0] = 1
    for m in range(1, n + 1):
        for j in range(1, m + 1):
            c[m][j] = c[m - 1][j - 1] + (m - 1) * c[m - 1][j]
    return c[n]


def lis(p):
    """最长严格递增子序列的长度。"""
    best = []
    import bisect
    for x in p:
        k = bisect.bisect_left(best, x)
        if k == len(best):
            best.append(x)
        else:
            best[k] = x
    return len(best)


def count_lis_at_least(n=6, L=5):
    """拓展 2：去掉若干个球后能严格递增，等价于最长递增子序列至少 L。"""
    return sum(1 for p in permutations(range(n)) if lis(p) >= L)
