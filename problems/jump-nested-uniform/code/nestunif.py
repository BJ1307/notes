"""第 361 题：x1 在 [0, N] 上均匀，x2 在 [0, x1] 上均匀……第一次小于 1 是第几步。"""
from math import exp, factorial, log

import numpy as np


def expected_exact(N):
    return 1.0 if N <= 1 else 1.0 + log(N)


def simulate_T(N, trials=400_000, seed=0, max_steps=200):
    """向量化模拟：每一步乘一个均匀数，记录第一次小于 1 的步数。"""
    rng = np.random.default_rng(seed)
    x = np.full(trials, float(N))
    T = np.zeros(trials, dtype=int)
    alive = np.ones(trials, dtype=bool)
    for k in range(1, max_steps + 1):
        x[alive] *= rng.random(alive.sum())
        hit = alive & (x < 1)
        T[hit] = k
        alive &= ~hit
        if not alive.any():
            break
    return T


def poisson_pmf(j, mu):
    return exp(-mu) * mu ** j / factorial(j)


def integral_equation(N, h=1e-3):
    """直接数值解 m(y) = 1 + (1/y) ∫_1^y m(x) dx（y ≥ 1），梯形法逐点推进，返回 m(N)。"""
    ys = np.arange(1.0, N + h / 2, h)
    m = np.empty_like(ys)
    m[0] = 1.0
    integral = 0.0
    for t in range(1, len(ys)):
        y = ys[t]
        # m[t] = 1 + (integral + h/2*(m[t-1] + m[t])) / y，解出 m[t]
        m[t] = (1 + (integral + h / 2 * m[t - 1]) / y) / (1 - h / (2 * y))
        integral += h / 2 * (m[t - 1] + m[t])
    return float(m[-1])


def toy_table():
    """N = 2 时的前几步：第一步落在 [0, 1) 的概率 1/2。"""
    return 0.5
