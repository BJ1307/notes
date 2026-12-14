"""抛 n 次硬币里一个模式出现几次（允许重叠）：精确分布、方差公式、重叠位移、相邻出现的间隔。只用来核对页面里的手算。"""
from fractions import Fraction as F
from itertools import product
import random


def count(seq, w):
    """seq 里 w 出现的次数，重叠的分开数（HHHH 里有两个 HHH）。"""
    L = len(w)
    return sum(seq[i:i + L] == w for i in range(len(seq) - L + 1))


def exact_dist(w, n=10):
    """枚举全部 2^n 个序列：P(N = k) 的精确分数，返回 {k: 概率}。"""
    out = {}
    for t in product("HT", repeat=n):
        k = count("".join(t), w)
        out[k] = out.get(k, 0) + 1
    return {k: F(v, 2 ** n) for k, v in sorted(out.items())}


def moments(dist):
    """由分布算均值和方差。"""
    m = sum(k * p for k, p in dist.items())
    v = sum(k * k * p for k, p in dist.items()) - m * m
    return m, v


def overlap_shifts(w):
    """位移 d（1 ≤ d < L）使得 w 往右移 d 格后和自己对得上：w[d:] == w[:L-d]。"""
    L = len(w)
    return [d for d in range(1, L) if w[d:] == w[:L - d]]


def pair_prob(w, d):
    """相隔 d 的两个位置同时出现 w 的概率（d ≥ 1）。"""
    L = len(w)
    if d >= L:
        return F(1, 4 ** L)
    return F(1, 2 ** (L + d)) if d in overlap_shifts(w) else F(0)


def var_formula(w, n=10):
    """Var(N) = Σ Var(I_i) + 2 Σ_{i<j} Cov(I_i, I_j)；相隔不少于 L 的两个位置独立。"""
    L = len(w)
    m = n - L + 1
    p = F(1, 2 ** L)
    v = m * p * (1 - p)
    for d in range(1, L):
        if m - d > 0:
            v += 2 * (m - d) * (pair_prob(w, d) - p * p)
    return v


def wait_formula(w):
    """E[T] = Σ 2^k，k 取所有“开头 = 结尾”的长度（含整个模式）= 2^L (1 + Σ_{d 重叠} 2^{-d})。"""
    L = len(w)
    return 2 ** L * (1 + sum(F(1, 2 ** d) for d in overlap_shifts(w)))


def gap_moments(w, kmax=400):
    """相邻两次出现的间隔 G 的均值和方差：从“刚出现一次”的状态出发，等下一次出现。"""
    import waitstates as WS
    L = len(w)
    tr = WS.transitions(w)
    # 刚出现一次后的匹配长度 = 最长的真重叠（不含整个模式）
    start = max([L - d for d in overlap_shifts(w)], default=0)
    prob = {start: 1.0}
    m1 = m2 = 0.0
    for k in range(1, kmax + 1):
        new, hit = {}, 0.0
        for s, pr in prob.items():
            for nxt in tr[s]:
                if nxt == L:
                    hit += pr / 2
                else:
                    new[nxt] = new.get(nxt, 0.0) + pr / 2
        m1 += k * hit
        m2 += k * k * hit
        prob = new
    return m1, m2 - m1 * m1


def wait_moments(w, kmax=400):
    """从头开始等的 T 的均值和方差。"""
    import waitstates as WS
    d = WS.wait_dist(w, kmax)
    m1 = sum(k * float(p) for k, p in enumerate(d, 1))
    m2 = sum(k * k * float(p) for k, p in enumerate(d, 1))
    return m1, m2 - m1 * m1


def simulate_counts(patterns, n=10, reps=200000, seed=0):
    """重复 reps 次“抛 n 次”，返回每个模式出现次数的样本均值和样本方差。"""
    rng = random.Random(seed)
    sums = {w: [0, 0] for w in patterns}
    for _ in range(reps):
        s = "".join(rng.choice("HT") for _ in range(n))
        for w in patterns:
            c = count(s, w)
            sums[w][0] += c
            sums[w][1] += c * c
    out = {}
    for w, (a, b) in sums.items():
        m = a / reps
        out[w] = (m, (b - reps * m * m) / (reps - 1))
    return out
