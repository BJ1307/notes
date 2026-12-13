"""n 个方差为 1、两两相关系数都等于 ρ 的随机变量：ρ 能取多少。只用来核对页面里的手算。"""
from fractions import Fraction as F
import numpy as np


def var_sum(n, rho):
    """Var(X₁ + … + Xₙ) = n + n(n − 1)ρ。"""
    return n + n * (n - 1) * rho


def min_rho(n):
    return F(-1, n - 1)


def equicorr(n, rho):
    return (1 - rho) * np.eye(n) + rho * np.ones((n, n))


def eigenvalues(n, rho):
    """等相关矩阵的特征值：1 + (n − 1)ρ（一次，特征向量全 1）和 1 − ρ（n − 1 次）。"""
    return np.sort(np.linalg.eigvalsh(equicorr(n, rho)))


def is_valid(n, rho, tol=1e-12):
    return np.linalg.eigvalsh(equicorr(n, rho)).min() >= -tol


def sample_three_cyclic(m=200000, seed=0):
    """X = (A − B)/√2，Y = (B − C)/√2，Z = (C − A)/√2：两两相关 −1/2，X + Y + Z = 0。"""
    rng = np.random.default_rng(seed)
    A, B, C = rng.standard_normal((3, m))
    return np.vstack([(A - B), (B - C), (C - A)]) / np.sqrt(2)


def sample_min(n, m=200000, seed=0):
    """Xᵢ = (Eᵢ − Ē)·√(n/(n − 1))：方差 1，两两相关 −1/(n − 1)，和恒为 0。"""
    rng = np.random.default_rng(seed)
    E = rng.standard_normal((n, m))
    return (E - E.mean(axis=0)) * np.sqrt(n / (n - 1))


def sample_equicorr(n, rho, m=200000, seed=0):
    """任意合法的 ρ：用特征分解开平方（边界上矩阵奇异也可以）。"""
    w, v = np.linalg.eigh(equicorr(n, rho))
    L = v @ np.diag(np.sqrt(np.clip(w, 0, None)))
    rng = np.random.default_rng(seed)
    return L @ rng.standard_normal((n, m))


def third_corr_range(r12, r23):
    """三个变量，已知 ρ₁₂、ρ₂₃ 时 ρ₁₃ 的范围：ρ₁₂ρ₂₃ ± √((1 − ρ₁₂²)(1 − ρ₂₃²))。"""
    c = r12 * r23
    s = np.sqrt((1 - r12 ** 2) * (1 - r23 ** 2))
    return c - s, c + s
