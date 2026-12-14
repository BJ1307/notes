"""第 331 题（citsec onsite）：青蛙跳。

一只青蛙每跳一次：以概率 p 前进一步，否则摔回 0。得分是到过的最远距离（= 连续成功的最长长度）。
"""
from math import comb
import numpy as np


def longest_run_pmf(n, p):
    """n 次独立试验里“最长连续成功”的分布。对每个 L 用动态规划算 P(最长 ≤ L)：
    状态 = 当前连续成功的长度（0..L），失败回到 0，成功加 1，超过 L 的路径丢掉。"""
    cdf = []
    for L in range(n + 1):
        v = np.zeros(L + 1); v[0] = 1.0
        for _ in range(n):
            nv = np.zeros(L + 1)
            nv[0] = v.sum() * (1 - p)
            nv[1:] = v[:-1] * p
            v = nv
        cdf.append(v.sum())
        if cdf[-1] > 1 - 1e-15:
            break
    return np.diff(np.r_[0.0, cdf])


def e_longest(n, p=0.5):
    q = longest_run_pmf(n, p)
    return float((np.arange(len(q)) * q).sum())


def approx_longest(n, p=0.5):
    """近似公式：log_{1/p}(n(1 − p)) + γ/ln(1/p) − 1/2。"""
    return np.log(n * (1 - p)) / np.log(1 / p) + 0.5772156649 / np.log(1 / p) - 0.5


def best_static_split(n=100, k=3, p=0.5):
    """“和”目标下，事先把 n 次分给 k 只青蛙的最好分法。"""
    E = [e_longest(m, p) if m > 0 else 0.0 for m in range(n + 1)]
    best = max(((a, b, n - a - b) for a in range(n + 1) for b in range(a, n + 1) if n - a - b >= b),
               key=lambda t: sum(E[x] for x in t))
    return best, sum(E[x] for x in best)


def three_frogs(policy, T=40_000, n=100, p=0.5, seed=1):
    """三只青蛙，返回 (最大值目标的平均, 和目标的平均)。policy(s, m, cur, t) 返回下一跳用哪只（向量化，T 局并行）。"""
    rng = np.random.default_rng(seed)
    s = np.zeros((T, 3), int); m = np.zeros((T, 3), int); cur = np.zeros(T, int)
    r = np.arange(T)
    for t in range(n):
        i = policy(s, m, cur, t)
        win = rng.random(T) < p
        s[r, i] = np.where(win, s[r, i] + 1, 0)
        m[r, i] = np.maximum(m[r, i], s[r, i])
        cur = i
    return m.max(1).mean(), m.sum(1).mean()


def pol_static(s, m, cur, t):
    return np.full(len(s), 0 if t < 33 else (1 if t < 66 else 2))


def pol_gap(s, m, cur, t):
    """跳“离刷新纪录最近”的那只：m − s 最小；平局时选纪录 m 小的。"""
    key = (m - s) * 1000 + m
    return key.argmin(1)


def pol_one(s, m, cur, t):
    return np.zeros(len(s), int)


def draw_p(rng, shape, prior):
    """U(0,1)，或 N(0.5, 0.2) 截断在 [0, 1]（落在外面的重抽）。"""
    if prior == "u":
        return rng.random(shape)
    P = rng.normal(0.5, 0.2, shape)
    bad = (P < 0) | (P > 1)
    while bad.any():
        P[bad] = rng.normal(0.5, 0.2, bad.sum())
        bad = (P < 0) | (P > 1)
    return P


def five_frogs(policy, prior="u", T=20_000, n=100, K=5, seed=2):
    """五只青蛙，p 从先验里抽（u：U(0,1)；n：N(0.5, 0.2) 截断在 [0, 1]）。得分 = 所有青蛙里到过的最远距离。
    你对每只的信念用 Beta(a, b)：均匀先验从 (1, 1) 出发；正态先验用矩匹配的 Beta(2.625, 2.625) 出发。"""
    rng = np.random.default_rng(seed)
    P = draw_p(rng, (T, K), prior)
    a0 = 1.0 if prior == "u" else 2.625
    a = np.full((T, K), a0); b = np.full((T, K), a0)
    s = np.zeros((T, K), int); m = np.zeros((T, K), int); cur = np.zeros(T, int)
    r = np.arange(T)
    for t in range(n):
        i = policy(s, m, a, b, cur, t, rng)
        win = rng.random(T) < P[r, i]
        s[r, i] = np.where(win, s[r, i] + 1, 0)
        m[r, i] = np.maximum(m[r, i], s[r, i])
        a[r, i] += win; b[r, i] += ~win
        cur = i
    return m.max(1).mean()


def oracle5(prior="u", T=20_000, n=100, K=5, seed=3):
    """知道每只的 p、一直跳最好的那只：E[最长连续成功 | p = max]。"""
    rng = np.random.default_rng(seed)
    P = draw_p(rng, (T, K), prior)
    x = rng.random((T, n)) < P.max(1, keepdims=True)
    run = np.zeros(T, int); best = np.zeros(T, int)
    for j in range(n):
        run = np.where(x[:, j], run + 1, 0); best = np.maximum(best, run)
    return best.mean()


def p5_greedy(s, m, a, b, cur, t, rng):
    return (a / (a + b)).argmax(1)


def p5_thompson(s, m, a, b, cur, t, rng):
    return rng.beta(a, b).argmax(1)


def p5_stay_thompson(s, m, a, b, cur, t, rng):
    """正在连续成功就不换；摔回 0 时再用 Thompson 抽样选下一只。"""
    r = np.arange(len(s))
    return np.where(s[r, cur] > 0, cur, rng.beta(a, b).argmax(1))


def p5_explore_commit(s, m, a, b, cur, t, rng, k=4):
    """前 20 跳每只试 4 次，之后一直跳后验均值最大的。"""
    return np.full(len(s), t // k) if t < 5 * k else (a / (a + b)).argmax(1)


GRID = np.linspace(0, 1, 20001)


def posterior_normal(k, f, mu=0.5, sd=0.2):
    """正态先验（截在 [0, 1]）下 k 次成功、f 次失败后的后验均值和标准差（数值积分）。"""
    w = np.exp(-0.5 * ((GRID - mu) / sd) ** 2) * GRID**k * (1 - GRID) ** f
    w /= w.sum()
    mean = (w * GRID).sum()
    return mean, np.sqrt((w * (GRID - mean) ** 2).sum())


def successes_to_reach(target=0.9, prior="u", f=0):
    """要多少次成功（f 次失败）后验均值才到 target。"""
    for k in range(1, 500):
        mean = (k + 1) / (k + f + 2) if prior == "u" else posterior_normal(k, f)[0]
        if mean >= target:
            return k
    return None


def tail_prob(x=0.9, prior="u"):
    """一只新青蛙的 p 超过 x 的先验概率。"""
    if prior == "u":
        return 1 - x
    w = np.exp(-0.5 * ((GRID - 0.5) / 0.2) ** 2); w /= w.sum()
    return float(w[GRID > x].sum())
