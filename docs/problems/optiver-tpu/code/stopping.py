"""第 11 页的最优停止：公式解、解析的“选门槛”算法、以及离散时间的动态规划（用来验证公式）。

模型：挂着的报价现在的 edge 是 e（美元）。theo 每个时钟随机走一步，所以 e 每个时钟变化 ±s（s = σ·数量）。
报价每个时钟以概率 p（≈ 速率 λ）被下一条同品种报价替换，替换了机会就没了。
现在打，拿 e − F（F 是手续费）；也可以等。问：e 到多少才该打？
"""
import numpy as np


def barrier(F, s, lam):
    """连续时间的答案：e* = F + s / sqrt(2 λ)。"""
    return F + s / np.sqrt(2 * lam)


def value_of_barrier(b, e0, F, s, lam):
    """从 e0 出发，“一碰到 b 就打”这条规则的期望收益：(b − F) · P(在被替换之前碰到 b)。
    P(碰到 b 之前没被替换) = exp(−γ (b − e0))，γ = sqrt(2λ) / s。"""
    g = np.sqrt(2 * lam) / s
    return np.where(b >= e0, (b - F) * np.exp(-g * (b - e0)), e0 - F)


def dp_threshold(F=25.0, s=8.0, p=0.0117, lo=-400.0, hi=400.0, h=0.5, iters=20000):
    """离散时间价值迭代：每个时钟 e 以 1/2 的概率 ±s 走一步，以概率 p 被杀死（价值 0）。
    V(e) = max(e − F, (1 − p) · [V(e + s) + V(e − s)] / 2)。返回“开始愿意打”的最小 e。"""
    x = np.arange(lo, hi + h, h)
    k = int(round(s / h))
    V = np.maximum(x - F, 0.0)
    for _ in range(iters):
        up = np.concatenate([V[k:], x[-k:] + s - F])          # 右边界外：远在门槛之上，直接打
        dn = np.concatenate([np.zeros(k), V[:-k]])             # 左边界外：几乎不可能回来，价值约 0
        cont = (1 - p) * 0.5 * (up + dn)
        newV = np.maximum(x - F, cont)
        if np.max(np.abs(newV - V)) < 1e-10:
            V = newV
            break
        V = newV
    stop = (x - F) >= cont - 1e-12
    return x[np.argmax(stop & (x > F))]
