"""N 个 U(0,1) 之和不超过 N/4 的概率。只用来核对页面里的手算。"""
from fractions import Fraction as F
from math import comb, factorial, exp, log, sqrt, erfc
import random


def irwin_hall_cdf(N, s):
    """P(X₁ + … + X_N ≤ s) = (1/N!) Σ_{k ≤ s} (−1)^k C(N, k) (s − k)^N（精确分数，s 为分数时）。"""
    s = F(s)
    tot = F(0)
    k = 0
    while k <= s and k <= N:
        tot += (-1) ** k * comb(N, k) * (s - k) ** N
        k += 1
    return tot / factorial(N)


def prob_quarter(N):
    return irwin_hall_cdf(N, F(N, 4))


def clt(N):
    """中心极限定理的近似：Φ((N/4 − N/2) / √(N/12))。"""
    z = (N / 4 - N / 2) / sqrt(N / 12)
    return 0.5 * erfc(-z / sqrt(2))


def chernoff_rate(a=0.25):
    """Cramér 速率：P ≈ exp(−N I(a))。I(a) = sup_θ [−θa − log E e^{−θX}]，E e^{−θX} = (1 − e^{−θ})/θ。返回 (θ*, e^{−I})。"""
    lo, hi = 0.01, 50.0
    g = lambda t: 1 / (exp(t) - 1) - 1 / t + a      # 导数为 0 的条件
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if g(mid) < 0 else (lo, mid)
    t = (lo + hi) / 2
    val = log((1 - exp(-t)) / t) + t * a            # log of per-variable bound
    return t, exp(val)


def chernoff_bound(N, theta=4.0, a=0.25):
    return ((1 - exp(-theta)) / theta * exp(theta * a)) ** N


def simulate(N, trials=200000, seed=0):
    rng = random.Random(seed)
    return sum(sum(rng.random() for _ in range(N)) <= N / 4 for _ in range(trials)) / trials
