"""木棍折成两段，再把较长的一段折成两段：三段能组成三角形的概率 2 ln 2 − 1。几种变体的对比。只用来核对页面。"""
import math

import numpy as np

EXACT_LONGER = 2 * math.log(2) - 1


def is_triangle(a, b, c):
    """三段之和为 1 时：能组成三角形 ⇔ 最长的一段小于 1/2。"""
    return np.maximum(np.maximum(a, b), c) < 0.5


def simulate(variant, n=2_000_000, seed=0):
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    v = rng.random(n)
    if variant == "两点同时":
        lo, hi = np.minimum(u, v), np.maximum(u, v)
        return is_triangle(lo, hi - lo, 1 - hi).mean()
    big = np.maximum(u, 1 - u)
    small = 1 - big
    if variant == "折较长的一段":
        return is_triangle(small, big * v, big * (1 - v)).mean()
    if variant == "随机挑一段（各一半）":
        pick_big = rng.random(n) < 0.5
        piece = np.where(pick_big, big, small)
        other = np.where(pick_big, small, big)
        return is_triangle(other, piece * v, piece * (1 - v)).mean()
    if variant == "按长度挑一段":
        pick_big = rng.random(n) < big
        piece = np.where(pick_big, big, small)
        other = np.where(pick_big, small, big)
        return is_triangle(other, piece * v, piece * (1 - v)).mean()
    raise ValueError(variant)


EXACT = {"两点同时": 0.25, "折较长的一段": EXACT_LONGER, "随机挑一段（各一半）": EXACT_LONGER / 2, "按长度挑一段": 0.25}


def cond_prob(l):
    """较长的一段长 l 时，再折一次能组成三角形的概率 1/l − 1。"""
    return 1 / l - 1


def integrate_check(m=200000):
    """数值积分 ∫_{1/2}^{1} 2(1/l − 1) dl。"""
    l = (np.arange(m) + 0.5) / m * 0.5 + 0.5
    return np.mean(2 * cond_prob(l)) * 0.5
