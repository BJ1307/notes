"""20 台老虎机（第 181 题）：编号 1–20，每台独立地一半好一半坏。每次投 1 元；坏的什么都不给；
好的以 1/2 的概率给 N 元（N 是编号）。钱无限、可以无限次投，怎么赚最多？追问：已知正好 10 台好 10 台坏。
纸笔结论：坏机器永远不吐钱，所以吐过一次就确定是好的；从 20 号往下试，每台试 k 次没吐钱就换下一台；
次数很多时，长期每次平均赚 E[最大的好编号]/2 − 1 ≈ 19/2 − 1 = 8.5；总次数 T 时 k ≈ log₂(T/20)。代码只用来核对。"""
from fractions import Fraction as F
from math import comb, log2


def single_play_value(N):
    """没试过的 N 号机投一次：(1/2)(1/2)N − 1 = N/4 − 1。"""
    return F(N, 4) - 1


def posterior_good(k, prior=F(1, 2)):
    """连续 k 次没吐钱以后，还是好机器的概率：prior·2^{−k} / (prior·2^{−k} + 1 − prior)。"""
    a = prior * F(1, 2 ** k)
    return a / (a + 1 - prior)


def expected_max_good_iid(n=20):
    """每台独立一半好：最大的好编号的期望 Σ N·P(N 好、比它大的都坏)。"""
    return sum(F(N, 2 ** (n - N + 1)) for N in range(1, n + 1))


def expected_max_good_fixed(n=20, g=10):
    """正好 g 台好（随机的 g 台）：最大编号的期望 g(n+1)/(g+1)。"""
    return F(g * (n + 1), g + 1)


def long_run_average(emax):
    return emax / 2 - 1


def expected_profit(T, k, n=20):
    """策略：从 n 号往下，每台最多试 k 次，吐钱就一直投它；全部试完没找到就不投。总次数 T 时的精确期望。"""
    from collections import defaultdict
    dist = {0: (1.0, 0.0)}                                # 已用次数 → (概率, 概率×累计收益)
    total = 0.0
    for N in range(n, 0, -1):
        new = defaultdict(lambda: [0.0, 0.0])
        for t, (p, ep) in dist.items():
            pf = 0.5 + 0.5 * 2.0 ** -k                    # 坏，或者好但 k 次都没吐
            new[t + k][0] += p * pf
            new[t + k][1] += ep * pf + p * pf * (-k)
            for j in range(1, k + 1):                     # 好，并且第 j 次吐钱
                pj = 0.5 * 2.0 ** -j
                rem = max(T - t - j, 0)
                total += ep * pj + p * pj * (-(j - 1) + (N - 1) + rem * (N / 2 - 1))
        dist = {t: tuple(v) for t, v in new.items()}
    return total + sum(ep for _, ep in dist.values())


def best_k(T, kmax=40):
    return max(range(1, kmax + 1), key=lambda k: expected_profit(T, k))


def rule_of_thumb(T):
    """纸笔：多试一次的收益 ≈ 2^{−k}·T/4，成本 ≈ 5，相等时 k ≈ log₂(T/20)。"""
    return log2(T / 20)


# ---------- 拓展 ----------

def expected_profit_q(T, k, q, n=20):
    """拓展 1：好机器每次吐钱的概率是 q（原题 q = 1/2）。其余同 expected_profit。"""
    from collections import defaultdict
    dist = {0: (1.0, 0.0)}
    total = 0.0
    for N in range(n, 0, -1):
        new = defaultdict(lambda: [0.0, 0.0])
        for t, (p, ep) in dist.items():
            pf = 0.5 + 0.5 * (1 - q) ** k
            new[t + k][0] += p * pf
            new[t + k][1] += ep * pf + p * pf * (-k)
            for j in range(1, k + 1):
                pj = 0.5 * (1 - q) ** (j - 1) * q
                rem = max(T - t - j, 0)
                total += ep * pj + p * pj * (-(j - 1) + (N - 1) + rem * (N * q - 1))
        dist = {t: tuple(v) for t, v in new.items()}
    return total + sum(ep for _, ep in dist.values())


def best_k_q(T, q, kmax=60):
    return max(range(1, kmax + 1), key=lambda k: expected_profit_q(T, k, q))


def rule_q(T, q, n=20):
    """纸笔：多试一次的收益 (1/2)(1−q)^k·q·T·(2q)，成本约 (1/2)·(n − 1)q；相等时 k = ln(2qT/(n−1)) / ln(1/(1−q))。"""
    from math import log
    return log(2 * q * T / (n - 1)) / log(1 / (1 - q))


def optimal_variable_k(T, n=20, kmax=40):
    """拓展 2：每台机器可以试不同的次数（也可以看剩余时间决定）。动态规划：V[N][t] = 已用 t 次、轮到 N 号时的最优期望。
    返回 V(从 n 号开始, 0) 和沿着“一直没找到”这条路每台试的次数。"""
    import numpy as np
    ts = np.arange(T + 1)
    V = np.zeros(T + 1)                                  # N = 0：没有机器了，不再投
    choice = {}
    for N in range(1, n + 1):
        best = np.full(T + 1, -np.inf)
        arg = np.zeros(T + 1, dtype=int)
        stop = np.zeros(T + 1)                          # 不试这台、也不试更低的：0
        for k in range(1, kmax + 1):
            val = np.zeros(T + 1)
            for j in range(1, k + 1):
                pj = 0.5 * 0.5 ** j
                rem = np.maximum(T - ts - j, 0)
                val += pj * (-(j - 1) + (N - 1) + rem * (N / 2 - 1))
            pf = 0.5 + 0.5 * 0.5 ** k
            nxt = np.where(ts + k <= T, V[np.minimum(ts + k, T)], 0.0)
            val += pf * (-k + nxt)
            val = np.where(ts + k <= T, val, -np.inf)
            better = val > best
            best = np.where(better, val, best)
            arg = np.where(better, k, arg)
        take = best > stop
        choice[N] = np.where(take, arg, 0)
        V = np.where(take, best, stop)
    path, t = [], 0
    for N in range(n, 0, -1):
        k = int(choice[N][t])
        path.append(k)
        t += k
    return float(V[0]), path


def expected_max_good_fixed_brute(n=20, g=10):
    """第 4 问核对：P(最大的好编号 = N) = C(N − 1, g − 1)/C(n, g)。"""
    return sum(F(N * comb(N - 1, g - 1), comb(n, g)) for N in range(g, n + 1))


def next_good_fixed(k, n=20, g=10):
    """第 4 问：正好 g 台好。最高的那台连续 k 次不吐后，下一台是好的概率。
    最高那台是好的概率 π = 1/(1 + 2^k)（先验 g/n = 1/2 时）；它好则剩下 g−1 好、它坏则剩下 g 好。"""
    prior = F(g, n)
    pi = posterior_good(k, prior)
    return pi * F(g - 1, n - 1) + (1 - pi) * F(g, n - 1)
