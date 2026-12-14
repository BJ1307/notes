"""两个盒子随机放球、随机取球（第 135 题）。

每回合二选一：放球（随机挑一个盒子放 1 个）或取球（随机挑一个盒子取 1 个，空盒取不到）。
状态 (x, y, t)：两个盒子里各有几个球，还剩几回合。两个盒子对称，所以把 (x, y) 排成 x ≤ y。"""
from functools import lru_cache
from math import comb, sqrt, pi, gamma, erf, exp
import numpy as np


def optimal(T=100):
    """动态规划：所有“看着盒子里有几个球再决定”的策略里，成功取球数期望的最大值。"""
    @lru_cache(maxsize=None)
    def V(x, y, t):
        if t == 0:
            return 0.0
        if x > y:
            x, y = y, x
        add = 0.5 * V(x + 1, y, t - 1) + 0.5 * V(x, y + 1, t - 1)
        rem = 0.0
        for c, nxt in ((x, (x - 1, y)), (y, (x, y - 1))):      # 各 1/2 挑中这个盒子
            rem += 0.5 * ((1 + V(*nxt, t - 1)) if c > 0 else V(x, y, t - 1))
        return max(add, rem)
    return V(0, 0, T)


def blind(a, r):
    """先放 a 次再取 r 次：盒子 1 收到 X ~ Bin(a, 1/2) 个球，被取 Y ~ Bin(r, 1/2) 次，
    成功数 = min(X, Y) + min(a − X, r − Y)。精确求和。"""
    tot = 0.0
    for x in range(a + 1):
        px = comb(a, x) / 2 ** a
        for y in range(r + 1):
            tot += px * comb(r, y) / 2 ** r * (min(x, y) + min(a - x, r - y))
    return tot


def formula(T=100):
    """T = 2N 时的公式：N − E|B − N|，B ~ Bin(2N, 1/2)，E|B − N| = N·C(2N, N)/4^N。"""
    N = T // 2
    return N - N * comb(2 * N, N) / 4 ** N


def m_boxes_exact(N, m):
    """追问 1：m 个盒子，先放 N 次再取 N 次。成功数 = Σ_i min(X_i, Y_i)，
    X_i、Y_i ~ Bin(N, 1/m) 相互独立（放和取是分开抽的），期望 = m·E[min(X, Y)]。"""
    p = 1 / m
    pmf = [comb(N, k) * p ** k * (1 - p) ** (N - k) for k in range(N + 1)]
    tail = np.cumsum(pmf[::-1])[::-1]                          # tail[k] = P(X ≥ k)
    e_min = sum(tail[k] ** 2 for k in range(1, N + 1))         # E[min] = Σ_k P(X ≥ k) P(Y ≥ k)
    return m * e_min


def m_boxes_approx(N, m):
    """正态近似：失败数 = (1/2)Σ|X_i − Y_i|，每个 X_i − Y_i ≈ N(0, 2N(1/m)(1 − 1/m))，
    所以期望成功数 ≈ N − sqrt(N(m − 1)/π)。"""
    return N - sqrt(N * (m - 1) / pi)


def walk_exact(n, d):
    """追问 2、3：d 维简单随机游走走 n 步后到原点的欧氏距离的期望，按位置分布精确计算。"""
    size = 2 * n + 1
    P = np.zeros((size,) * d)
    P[(n,) * d] = 1.0
    for _ in range(n):
        Q = np.zeros_like(P)
        for ax in range(d):
            Q += (np.roll(P, 1, axis=ax) + np.roll(P, -1, axis=ax)) / (2 * d)
        P = Q
    grids = np.meshgrid(*([np.arange(-n, n + 1)] * d), indexing="ij")
    r = np.sqrt(sum(g.astype(float) ** 2 for g in grids))
    return float((P * r).sum())


def walk_approx(n, d):
    """中心极限定理：S_n ≈ N(0, (n/d) I_d)，|S_n| = sqrt(n/d)·χ_d，E χ_d = √2 Γ((d+1)/2)/Γ(d/2)。"""
    return sqrt(2 * n / d) * gamma((d + 1) / 2) / gamma(d / 2)


def pq_exact(N, p, q):
    """追问 4：放球挑盒子 1 的概率 p、取球挑盒子 1 的概率 q，先放 N 次再取 N 次。
    成功数 = N − |X − Y|，X ~ Bin(N, p)，Y ~ Bin(N, q)。"""
    px = [comb(N, k) * p ** k * (1 - p) ** (N - k) for k in range(N + 1)]
    qy = [comb(N, k) * q ** k * (1 - q) ** (N - k) for k in range(N + 1)]
    e = sum(px[i] * qy[j] * abs(i - j) for i in range(N + 1) for j in range(N + 1))
    return N - e


def pq_approx(N, p, q):
    """正态近似：X − Y ≈ N(μ, σ²)，μ = N(p − q)，σ² = N[p(1−p) + q(1−q)]；
    折叠正态 E|Z| = σ sqrt(2/π) exp(−μ²/2σ²) + μ (1 − 2Φ(−μ/σ))。"""
    mu, s = N * (p - q), sqrt(N * (p * (1 - p) + q * (1 - q)))
    if s == 0:
        return N - abs(mu)
    phi = 0.5 * (1 + erf((-abs(mu) / s) / sqrt(2)))
    return N - (s * sqrt(2 / pi) * exp(-mu * mu / (2 * s * s)) + abs(mu) * (1 - 2 * phi))


def simulate(T=100, seed=3):
    """按“先放 T/2 次再取 T/2 次”玩一局，记录每回合两个盒子的球数和是否取空。"""
    rng = np.random.default_rng(seed)
    x = y = 0
    rows = []
    for t in range(T):
        box = rng.integers(2)
        if t < T // 2:
            x, y = (x + 1, y) if box == 0 else (x, y + 1)
            rows.append((t + 1, "放", box + 1, x, y, ""))
        else:
            ok = (x if box == 0 else y) > 0
            if ok:
                x, y = (x - 1, y) if box == 0 else (x, y - 1)
            rows.append((t + 1, "取", box + 1, x, y, "成功" if ok else "空盒"))
    return rows


# ---------- 拓展 ----------

def _binom_pmf(n, p):
    from math import comb
    return [comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]


def controlled_place(a, T=100):
    """拓展 1：放球时可以自己挑盒子（两个盒子各放 a/2 个），取球仍随机。先放 a 次再取 T − a 次的期望成功数。"""
    h, r = a // 2, T - a
    return sum(pr * (min(h, y) + min(a - h, r - y)) for y, pr in enumerate(_binom_pmf(r, 0.5)))


def pq_split(a, r, p, q):
    """拓展 2：放 a 次（每次挑盒子 1 的概率 p）、再取 r 次（挑盒子 1 的概率 q），期望成功数。"""
    px, py = _binom_pmf(a, p), _binom_pmf(r, q)
    return sum(px[x] * py[y] * (min(x, y) + min(a - x, r - y)) for x in range(a + 1) for y in range(r + 1))
