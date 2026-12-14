"""两人掷骰子沿 1000 个点前进、先落在某点的人拿这点的 1 美元（第 196 题）。对手先掷。
纸笔结论：均值为 μ 的骰子落在远处某一点的概率约 1/μ；两人都落到的点约占 1/(μ_慢 μ_快)，几乎总是快的人先到。
快的人约得 N/μ_快，慢的人约得 N(μ_快 − 1)/(μ_慢 μ_快)。d6 对 d10：选 d6，约 233.8 对 181.8；d4 对 d6 一阶打平（各 285.7），
精确计算选 d4（285.98 对 284.43）。代码只用来核对。"""
import numpy as np


def land_probs(d, N, R=None):
    """a[k, x] = 第 k 次掷完正好落在 x 的概率（k = 0..R，x = 0..N；从 0 出发，超过 N 就不再记）。"""
    R = N + 1 if R is None else R
    a = np.zeros((R + 1, N + 1))
    a[0, 0] = 1.0
    for k in range(1, R + 1):
        for s in range(1, d + 1):
            a[k, s:] += a[k - 1, :N + 1 - s] / d
    return a


def race(d_opp, d_me, N=1000):
    """精确期望：返回 (你的期望, 对手的期望)。对手的第 k 次在你的第 k 次之前。
    你第 j 次落在 x 时拿到钱，当且仅当对手在他的前 j 次里没落在 x。"""
    A = land_probs(d_opp, N)
    B = land_probs(d_me, N)
    cumA = np.cumsum(A, axis=0)
    cumB = np.cumsum(B, axis=0)
    me = (B[1:, 1:] * (1 - cumA[1:, 1:])).sum()
    opp = (A[1:, 1:] * (1 - cumB[:-1, 1:])).sum()
    return float(me), float(opp)


def first_order(d_slow, d_fast, N=1000):
    """一阶估计：快的人 N/μ_f，慢的人 N/μ_s − N/(μ_s μ_f)。"""
    ms, mf = (d_slow + 1) / 2, (d_fast + 1) / 2
    return N / ms - N / (ms * mf), N / mf


def decompose(d_opp, d_me, N=1000):
    """你落到的点数的期望、其中被对手先拿走的期望、两人都落到的点数的期望。"""
    A = land_probs(d_opp, N)
    B = land_probs(d_me, N)
    cumA = np.cumsum(A, axis=0)
    lands = B[1:, 1:].sum()
    lost = (B[1:, 1:] * cumA[1:, 1:]).sum()
    both = (B[1:, 1:].sum(axis=0) * A[1:, 1:].sum(axis=0)).sum()
    return float(lands), float(lost), float(both)


def simulate(d_opp, d_me, N=1000, games=20000, seed=1):
    """模拟（只用来看收益的标准差）：返回 (你的均值, 你的标准差)。"""
    rng = np.random.default_rng(seed)
    claimed = np.zeros((games, N + 1), bool)
    po = np.zeros(games, int); pm = np.zeros(games, int); sm = np.zeros(games)
    idx = np.arange(games)
    while (po <= N).any() or (pm <= N).any():
        po += rng.integers(1, d_opp + 1, games)
        new = (po <= N) & ~claimed[idx, np.minimum(po, N)]
        claimed[idx[new], po[new]] = True
        pm += rng.integers(1, d_me + 1, games)
        new = (pm <= N) & ~claimed[idx, np.minimum(pm, N)]
        sm += new
        claimed[idx[new], pm[new]] = True
    return float(sm.mean()), float(sm.std())


# ---------- 拓展 ----------

def race_me_first(d_me, d_opp, N=1000):
    """拓展 1：你先掷。race(a, b) 里 a 先掷、返回 (b 的期望, a 的期望)，所以把你放在 a 的位置。返回 (你的期望, 对手的期望)。"""
    opp, me = race(d_me, d_opp, N)
    return me, opp


def pick_rule(n, m, N=1000):
    """拓展 2：n < m 面。一阶：慢的人 N(μ_m − 1)/(μ_n μ_m)，快的人 N/μ_m，慢的更好当且仅当 m > n + 2。
    返回 (你选 n 面时的精确期望, 你选 m 面时的精确期望)，对手都先掷。"""
    return race(m, n, N)[0], race(n, m, N)[0]
