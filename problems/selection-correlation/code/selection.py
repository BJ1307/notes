"""第 78 题：IQ 和 EQ 在全体人群里相关系数为 0；只看大学生，还是 0 吗？

  population(n, seed)        两个独立的标准正态：智商分数 iq、情商分数 eq
  select(iq, eq, rule, q)    几种"录取"方式，都录取比例 q：
      "iq"    只看智商：iq 排名前 q
      "sum"   看总分：iq + eq 排名前 q（补偿式：一项弱可以用另一项补）
      "and"   两项都要过线：iq、eq 各自超过 √q 分位（独立时总录取比例 = q）
      "or"    任一项特别突出就录：iq 或 eq 超过阈值，使总录取比例 = q
      "soft"  不是硬门槛：录取概率 = logistic(3 · (iq + eq) − c)，c 让平均录取率 = q
  theory_sum(q)              "sum" 规则下相关系数的公式 (k − 1)/(k + 1)，k 是截尾正态的方差
  conditional_corr(rho, a)   另一种选择：只看 |x| > a 的样本（"危机时期"），原本相关 rho 的两个变量测出来的相关
  soft_prob / ipw_demo       软录取的概率；按 1/概率 加权能把全体人群的相关找回来
  close_pair_theory(c)       只留下两项接近（差的绝对值 < c）的人：正相关
随机数用 splitmix64 + Box–Muller，固定种子，结果可以复现。
"""
from math import erf, exp, pi, sqrt

import numpy as np

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)


def normals(seed, n):
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, 2 * n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        z = z ^ (z >> np.uint64(31))
    u1 = ((z[0::2] >> np.uint64(11)).astype(np.float64) + 1.0) * 2.0 ** -53
    u2 = (z[1::2] >> np.uint64(11)).astype(np.float64) * 2.0 ** -53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def uniforms01(seed, n):
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) * 2.0 ** -53


def population(n, seed):
    z = normals(seed, 2 * n)
    return z[:n], z[n:]


def phi(x):
    return exp(-x * x / 2) / sqrt(2 * pi)


def Phi(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def inv_Phi(p):
    """标准正态分布函数的反函数（二分法，够用）。"""
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if Phi(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def truncated_var(a):
    """标准正态只保留 > a 的部分，剩下部分的方差 k = 1 + a·λ − λ²，λ = φ(a)/(1 − Φ(a))。"""
    lam = phi(a) / (1 - Phi(a))
    return 1 + a * lam - lam * lam


def theory_sum(q):
    """S = iq + eq、D = iq − eq 相互独立；只按 S 截取前 q：Var(S) 变成 2k，Var(D) 仍是 2。
    cov(iq, eq) = (Var S − Var D)/4，var(iq) = (Var S + Var D)/4，所以相关系数 = (k − 1)/(k + 1)。"""
    k = truncated_var(inv_Phi(1 - q))
    return (k - 1) / (k + 1)


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def soft_prob(iq, eq, q, slope=3.0):
    """软录取的概率：logistic(slope·(iq + eq) − c)，二分找常数 c，让平均录取概率 = q。"""
    s = slope * (iq + eq)
    lo, hi = -50.0, 50.0
    for _ in range(80):
        c = (lo + hi) / 2
        if np.mean(1 / (1 + np.exp(-(s - c)))) > q:
            lo = c
        else:
            hi = c
    return 1 / (1 + np.exp(-(s - c)))


def weighted_corr(x, y, w):
    """带权重的相关系数：均值、协方差、方差都按权重 w 加权。"""
    w = w / w.sum()
    mx, my = w @ x, w @ y
    dx, dy = x - mx, y - my
    return float((w @ (dx * dy)) / np.sqrt((w @ (dx * dx)) * (w @ (dy * dy))))


def ipw_demo(iq, eq, q=0.3, slope=3.0):
    """软录取以后：录取者里直接算的相关、按 1/录取概率 加权的相关（逆概率加权）、加权后的智商均值。"""
    p = soft_prob(iq, eq, q, slope)
    m = uniforms01(777, len(iq)) < p
    w = 1 / p[m]
    return corr(iq[m], eq[m]), weighted_corr(iq[m], eq[m], w), float(w @ iq[m] / w.sum()), float(iq[m].mean()), float(w.max() / w.sum())


def close_pair_theory(c):
    """只留下 |iq − eq| < c 的人（两项接近）。D = iq − eq ~ N(0, 2)，S 不受影响；
    w = Var(D)/2 = 截尾在 |Z| < c/√2 的标准正态的方差 = 1 − 2bφ(b)/(2Φ(b) − 1)，相关 = (1 − w)/(1 + w)。"""
    b = c / sqrt(2)
    w = 1 - 2 * b * phi(b) / (2 * Phi(b) - 1)
    return (1 - w) / (1 + w)


def select(iq, eq, rule, q):
    n = len(iq)
    if rule == "none":
        return np.ones(n, bool)
    if rule == "iq":
        return iq > np.quantile(iq, 1 - q)
    if rule == "sum":
        s = iq + eq
        return s > np.quantile(s, 1 - q)
    if rule == "and":
        t = inv_Phi(1 - sqrt(q))                    # 每一项过线的概率 √q，独立时两项都过 = q
        return (iq > t) & (eq > t)
    if rule == "or":
        t = inv_Phi(sqrt(1 - q))                    # 两项都不过线的概率 (1 − p)² = 1 − q
        return (iq > t) | (eq > t)
    if rule == "soft":
        return uniforms01(777, len(iq)) < soft_prob(iq, eq, q)   # 按概率抽签
    raise ValueError(rule)


def table(iq, eq, q=0.3):
    out = []
    for rule in ["none", "iq", "and", "sum", "or", "soft"]:
        m = select(iq, eq, rule, q)
        out.append((rule, float(m.mean()), corr(iq[m], eq[m])))
    return out


def corr_vs_q(iq, eq, qs, rule="sum"):
    return [corr(iq[m], eq[m]) for m in (select(iq, eq, rule, q) for q in qs)]


def conditional_corr(rho, a):
    """X、Y 二元正态，相关 rho。只保留 |X| > a 的样本：Y = rho X + √(1 − rho²) e，e 不受影响，
    X 的方差变成 v = E[X² | |X| > a] = 1 + a·φ(a)/(1 − Φ(a))，相关系数 = rho √v / √(rho² v + 1 − rho²)。"""
    v = 1 + a * phi(a) / (1 - Phi(a))               # E[X² | |X| > a]（均值为 0）
    return rho * sqrt(v) / sqrt(rho * rho * v + 1 - rho * rho)


def conditional_corr_sim(rho, a, n=400000, seed=9):
    x, e = population(n, seed)
    y = rho * x + sqrt(1 - rho * rho) * e
    m = np.abs(x) > a
    return corr(x[m], y[m])


if __name__ == "__main__":
    iq, eq = population(200000, 3)
    for r in table(iq, eq):
        print(r)
    print("理论（sum，q=0.3）：", theory_sum(0.3))
    print("危机时期：", conditional_corr(0.3, 1.5), conditional_corr_sim(0.3, 1.5))
