"""n1 个红、n2 个蓝随机排成一排，C = 相邻两个颜色不同的对数：精确的均值、方差、分布，以及模拟和检验。"""
from fractions import Fraction as F
from itertools import combinations
from math import comb, sqrt

import numpy as np
from scipy.stats import norm


def exact_mean(n1, n2):
    """E[C] = (N - 1) * P(相邻一对异色) = 2 n1 n2 / N。"""
    N = n1 + n2
    return F(2 * n1 * n2, N)


def pair_probs(n1, n2):
    """指示变量的三种概率：一对异色；相邻两对都异色（三个位置交替）；不相邻两对都异色。"""
    N = n1 + n2
    p = F(2 * n1 * n2, N * (N - 1))
    q_adj = F(n1 * n2 * (n1 - 1) + n2 * n1 * (n2 - 1), N * (N - 1) * (N - 2)) if N >= 3 else F(0)
    q_dis = F(4 * n1 * (n1 - 1) * n2 * (n2 - 1), N * (N - 1) * (N - 2) * (N - 3)) if N >= 4 else F(0)
    return p, q_adj, q_dis


def exact_var(n1, n2):
    """Var(C)：用指示变量的方差和协方差逐项加起来。"""
    N = n1 + n2
    p, q_adj, q_dis = pair_probs(n1, n2)
    k = N - 1                                   # 指示变量个数
    n_adj = max(N - 2, 0)                       # 相邻的 (i, i+1) 对数
    n_dis = k * (k - 1) // 2 - n_adj            # 不相邻的对数
    return k * p * (1 - p) + 2 * n_adj * (q_adj - p * p) + 2 * n_dis * (q_dis - p * p)


def var_formula(n1, n2):
    """游程检验（Wald–Wolfowitz）里的公式，用来对照。"""
    N = n1 + n2
    return F(2 * n1 * n2 * (2 * n1 * n2 - N), N * N * (N - 1))


def exact_pmf(n1, n2):
    """C 的精确分布：C + 1 = 段数 R；R = 2k 时两种颜色各 k 段，R = 2k + 1 时一种 k + 1 段、另一种 k 段。"""
    N = n1 + n2
    tot = comb(N, n1)
    pmf = {}
    for r in range(2, N + 1):
        k = r // 2
        if r % 2 == 0:
            ways = 2 * comb(n1 - 1, k - 1) * comb(n2 - 1, k - 1)
        else:
            ways = comb(n1 - 1, k) * comb(n2 - 1, k - 1) + comb(n1 - 1, k - 1) * comb(n2 - 1, k)
        if ways:
            pmf[r - 1] = F(ways, tot)
    return pmf


def brute(n1, n2):
    """枚举红球占哪些位置，每种排列等可能。"""
    N = n1 + n2
    out = {}
    for reds in combinations(range(N), n1):
        s = [0] * N
        for i in reds:
            s[i] = 1
        c = sum(s[i] != s[i + 1] for i in range(N - 1))
        out[c] = out.get(c, 0) + 1
    tot = comb(N, n1)
    return {c: F(v, tot) for c, v in sorted(out.items())}


def simulate(n1, n2, M, rng):
    boxes = np.array([0] * n1 + [1] * n2, dtype=np.int8)
    perms = rng.permuted(np.tile(boxes, (M, 1)), axis=1)
    return (perms[:, 1:] != perms[:, :-1]).sum(axis=1)


def z_test(C, mu, level=0.95):
    M = len(C)
    mean = C.mean()
    se = C.std(ddof=1) / sqrt(M)
    zc = norm.ppf(0.5 + level / 2)
    z = (mean - mu) / se
    return dict(M=M, mean=mean, sd=C.std(ddof=1), se=se, lo=mean - zc * se, hi=mean + zc * se, z=z,
                p=2 * norm.sf(abs(z)))


def runs_needed(sigma, eps, level=0.95):
    """要让 95% 置信区间的半宽不超过 eps，需要的模拟次数。"""
    zc = norm.ppf(0.5 + level / 2)
    return int(np.ceil((zc * sigma / eps) ** 2))


def repeated_z(n1, n2, M, R, seed=0):
    """把“做 M 次模拟、算一个 z”重复 R 遍。"""
    rng = np.random.default_rng(seed)
    mu = float(exact_mean(n1, n2))
    return np.array([z_test(simulate(n1, n2, M, rng), mu)["z"] for _ in range(R)])
