"""X ~ N(0, 1)，Y ~ N(0, 4)，抛公平硬币：正面 Z = X，反面 Z = Y。Z 的密度、分布函数、矩、看到 z 以后是正面的概率。只用来核对页面。"""
import math

import numpy as np


def phi(x):
    return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def Phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def pdf(z):
    """½ φ(z) + ½ · (1/2) φ(z/2)。"""
    return 0.5 * phi(z) + 0.25 * phi(z / 2)


def cdf(z):
    return 0.5 * Phi(z) + 0.5 * Phi(z / 2)


def moments():
    """E[Z]、Var(Z)、E[Z⁴]、峰度。"""
    var = 0.5 * 1 + 0.5 * 4
    m4 = 0.5 * 3 * 1 + 0.5 * 3 * 16
    return 0.0, var, m4, m4 / var ** 2


def posterior_heads(z):
    """看到 Z = z 以后，硬币是正面的概率。"""
    a = 0.5 * phi(z)
    b = 0.25 * phi(z / 2)
    return a / (a + b)


def simulate(n=1_000_000, seed=0):
    rng = np.random.default_rng(seed)
    heads = rng.random(n) < 0.5
    x = rng.normal(0, 1, n)
    y = rng.normal(0, 2, n)
    return np.where(heads, x, y)


def wrong_sum(n=1_000_000, seed=1):
    """常见的错误：把 Z 当成 ½X + ½Y（它是正态，方差 1/4 + 1 = 5/4）。"""
    rng = np.random.default_rng(seed)
    return 0.5 * rng.normal(0, 1, n) + 0.5 * rng.normal(0, 2, n)


def tail_prob(c):
    """P(|Z| > c) = ½·2(1 − Φ(c)) + ½·2(1 − Φ(c/2))。"""
    return (1 - Phi(c)) + (1 - Phi(c / 2))
