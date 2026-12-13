"""不知道偏差的硬币猜 100 次（第 158 题）：每次猜正反，猜对 +1、猜错 −1，每次之后看到结果。
策略：猜到目前为止出现得多的那一面（一样多时随便猜）。
纸笔结论：p 已知时值 100|2p − 1|；p = 1/2 时任何策略都是 0；p 在 [0, 1] 上均匀时约 47.6。
代码只用来核对。"""
from fractions import Fraction as F
from math import comb
import random


def gain_uniform(t):
    """p 均匀时第 t+1 次（已经看了 t 次）的期望收益：|2h − t|/(t + 2) 对 h 在 0..t 上均匀取平均。"""
    return F(sum(abs(2 * h - t) for h in range(t + 1)), (t + 1) * (t + 2))


def ev_uniform(n=100):
    """p 均匀时整局的期望。"""
    return sum(gain_uniform(t) for t in range(n))


def ev_uniform_closed(n=100):
    """n 为偶数时的闭式：第 t 次收益是 k/(2k+1)，k = ⌈t/2⌉。"""
    tot = F(0)
    for t in range(1, n):
        k = (t + 1) // 2
        tot += F(k, 2 * k + 1)
    return tot


def ev_given_p(p, n=100):
    """p 固定时“跟多数”的期望（平局时期望 0）。"""
    tot = 0.0
    for t in range(n):
        for h in range(t + 1):
            pr = comb(t, h) * p ** h * (1 - p) ** (t - h)
            if 2 * h != t:
                tot += pr * (2 * p - 1) * (1 if 2 * h > t else -1)
    return tot


def break_even(target=10.0, n=100):
    """跟多数的期望等于 target 时的 p（> 1/2 的那个）。"""
    lo, hi = 0.5, 1.0
    for _ in range(60):
        m = (lo + hi) / 2
        if ev_given_p(m, n) < target:
            lo = m
        else:
            hi = m
    return lo


def approx_ev(eps, n=100):
    """纸笔近似：p = 1/2 + ε 时，期望 ≈ 2ε·n − 1/(2ε)（学习期的损失约 1/(2ε)）。"""
    return 2 * eps * n - 1 / (2 * eps)


def simulate(trials=100_000, n=100, seed=1, p=None):
    """p=None 时每局 p ~ U(0, 1)。"""
    rng = random.Random(seed)
    tot = 0
    for _ in range(trials):
        q = rng.random() if p is None else p
        h = t = 0
        s = 0
        for _ in range(n):
            guess_h = (2 * h > t) or (2 * h == t and rng.random() < 0.5)
            heads = rng.random() < q
            s += 1 if guess_h == heads else -1
            h += heads
            t += 1
        tot += s
    return tot / trials


def learning_loss(n):
    """p 均匀、n 次时“知道 p”比“跟多数”多赚多少：n/2 − Σ_{t=1}^{n−1} k/(2k+1)，k = ⌈t/2⌉（浮点数，n 可以到 10⁶）。"""
    s = 0.0
    for t in range(1, n):
        k = (t + 1) // 2
        s += k / (2 * k + 1)
    return n / 2 - s
