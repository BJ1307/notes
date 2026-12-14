"""第 356 题：掷公平骰子直到第一次出现 1 的期望次数；已知在那之前没出现过 2 时的期望次数。"""
from fractions import Fraction as F

import numpy as np


def pmf_unconditional(k):
    return F(5, 6) ** (k - 1) * F(1, 6)


def pmf_joint(k):
    """第 k 次第一次掷出 1，且前 k-1 次没有 2（前面都是 3、4、5、6）。"""
    return F(4, 6) ** (k - 1) * F(1, 6)


def exact_tables(K=400):
    """截断到 K 项的精确求和（尾巴小于 (5/6)^K，可以忽略）。"""
    e_unc = sum(k * pmf_unconditional(k) for k in range(1, K + 1))
    p_cond = sum(pmf_joint(k) for k in range(1, K + 1))
    e_cond = sum(k * pmf_joint(k) for k in range(1, K + 1)) / p_cond
    return float(e_unc), float(p_cond), float(e_cond)


def simulate(n=1_000_000, seed=0):
    """一次性模拟：每条序列掷到第一次出现 1 或 2 为止就能判断。
    T = 第一次出现 1 的位置；“之前没有 2”等价于第一次出现 {1, 2} 时是 1。"""
    rng = np.random.default_rng(seed)
    t_unc = rng.geometric(1 / 6, n)                           # 第一次出现 1 的位置
    t12 = rng.geometric(1 / 3, n)                             # 第一次出现 1 或 2 的位置
    which = rng.integers(1, 3, n)                             # 那一次是 1 还是 2，各一半，和 t12 独立
    keep = which == 1
    return dict(e_unc=float(t_unc.mean()), p_keep=float(keep.mean()), e_cond=float(t12[keep].mean()), n_keep=int(keep.sum()))


def simulate_brute(n=200_000, seed=1):
    """更“笨”的模拟：真的一次一次掷骰子，不用任何化简。"""
    rng = np.random.default_rng(seed)
    lens, ok = [], []
    for _ in range(n):
        saw2, k = False, 0
        while True:
            k += 1
            r = rng.integers(1, 7)
            if r == 2:
                saw2 = True
            if r == 1:
                break
        lens.append(k); ok.append(not saw2)
    lens, ok = np.array(lens), np.array(ok)
    return dict(e_unc=float(lens.mean()), p_keep=float(ok.mean()), e_cond=float(lens[ok].mean()), n_keep=int(ok.sum()))


def general(n_faces, m_forbidden):
    """n 面骰子，等一个指定面，条件是之前没出现过指定的 m 个别的面：期望 n / (m + 1)。"""
    return F(n_faces, m_forbidden + 1)
