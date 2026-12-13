"""P(a·(X, Y) > 0, b·(X, Y) > 0)：高斯时的公式、几何角度、几种非高斯分布，以及奇异的 ρ。"""
from fractions import Fraction as F
from math import acos, asin, atan, pi, sqrt

import numpy as np

A = np.array([1.0, 1.0])   # X + Y
B = np.array([1.0, 2.0])   # X + 2Y


def sigma(rho):
    return np.array([[1.0, rho], [rho, 1.0]])


def moments(rho, a=A, b=B):
    """U = a·(X, Y)、V = b·(X, Y) 的方差和协方差。"""
    S = sigma(rho)
    return float(a @ S @ a), float(b @ S @ b), float(a @ S @ b)


def eff_corr(rho, a=A, b=B):
    vu, vv, c = moments(rho, a, b)
    return c / sqrt(vu * vv)


def eff_corr_closed(rho):
    """X + Y 和 X + 2Y 的相关系数：3√(1+ρ) / √(2(5+4ρ))。"""
    return 3 * sqrt(1 + rho) / sqrt(2 * (5 + 4 * rho))


def quadrant(r):
    """(U, V) 标准二元正态、相关系数 r 时，P(U > 0, V > 0)。"""
    return 0.25 + asin(r) / (2 * pi)


def gaussian_prob(rho, a=A, b=B):
    """联合正态、Cov = ρ 时的概率；ρ = -1 时 X + Y ≡ 0，严格不等式的概率是 0。"""
    vu, vv, _ = moments(rho, a, b)
    if vu < 1e-15 or vv < 1e-15:
        return 0.0
    return quadrant(max(-1.0, min(1.0, eff_corr(rho, a, b))))


def wedge_angle(a=A, b=B):
    """独立标准正态时，{a·z > 0, b·z > 0} 是一个张角为 π - (a 与 b 的夹角) 的楔形。"""
    cos_ab = float(a @ b) / sqrt(float(a @ a) * float(b @ b))
    return pi - acos(cos_ab)


def rademacher_prob():
    """X、Y 独立，各自等可能取 ±1。"""
    tot = F(0)
    for x in (-1, 1):
        for y in (-1, 1):
            if x + y > 0 and x + 2 * y > 0:
                tot += F(1, 4)
    return tot


def uniform_prob():
    """X、Y 独立，在 [-√3, √3] 上均匀：面积比，精确值 7/16。"""
    return F(2, 1) - F(1, 4), F(4, 1)


def two_point(q):
    """X 以概率 q 取 a、以 1 - q 取 -b，均值 0、方差 1：a = √((1-q)/q)，b = √(q/(1-q))。"""
    return sqrt((1 - q) / q), sqrt(q / (1 - q))


def two_point_prob(q):
    """X、Y 独立同分布于上面的两点分布时，枚举 4 种情况。"""
    a, b = two_point(q)
    vals = [(a, q), (-b, 1 - q)]
    tot = 0.0
    for x, px in vals:
        for y, py in vals:
            if x + y > 0 and x + 2 * y > 0:
                tot += px * py
    return tot


def two_point_formula(q):
    return q * q + q * (1 - q) * (int(q < 1 / 3) + int(q < 1 / 2))


def correlated_rademacher_prob(rho):
    """X、Z 独立等可能取 ±1，Y = ρX + √(1-ρ²) Z：均值 0、方差 1、Cov(X, Y) = ρ，但不是正态。"""
    s = sqrt(1 - rho * rho)
    tot = 0.0
    for x in (-1, 1):
        for z in (-1, 1):
            y = rho * x + s * z
            if x + y > 1e-12 and x + 2 * y > 1e-12:
                tot += 0.25
    return tot


def mc(sampler, M, rng):
    X, Y = sampler(M, rng)
    return float(np.mean((X + Y > 0) & (X + 2 * Y > 0)))


def gauss_sampler(rho):
    def f(M, rng):
        Z = rng.standard_normal((2, M))
        X = Z[0]
        Y = rho * Z[0] + sqrt(max(0.0, 1 - rho * rho)) * Z[1]
        return X, Y
    return f


def uniform_sampler(M, rng):
    U = rng.uniform(-sqrt(3), sqrt(3), size=(2, M))
    return U[0], U[1]


EXACT0 = 0.5 - atan(1 / 3) / (2 * pi)   # ρ = 0 时的精确值
