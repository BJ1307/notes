"""一枚公平硬币上的两个赌注和分档借钱。

正面：押 2 赢 3（每押 1 块，赢了净赚 1.5）。反面：押 5 赢 4（每押 1 块，赢了净赚 0.8）。两个押的是同一次抛硬币。
借钱：第 1 个 100 块利率 1%，第 2 个 100 块 2%，……，每多 100 块利率加 1%。
自己的钱 W（本页取 100）。押注要用现金付（押注总额不能超过手里的钱），结果出来后先还本息。"""
from fractions import Fraction as Fr
from math import log

import numpy as np

W = 100.0
B1, B2 = Fr(3, 2), Fr(4, 5)           # 正面、反面每 1 块的净赢
P = Fr(1, 2)                           # 公平硬币
PI_H, PI_T = 1 / (1 + B1), 1 / (1 + B2)   # “只在正面赔 1 块”的价格 0.4，“只在反面赔 1 块”的价格 5/9
RF = 1 / (PI_H + PI_T) - 1             # 两个合起来是一张无风险债券，收益 2/43
HEDGE = (1 + B2, 1 + B1)               # 对冲比例 正面 : 反面 = 1.8 : 2.5 = 18 : 25


def kelly_single():
    """只有正面一个赌注（手里的现金收益 0）：Kelly 比例 f = p − q / b = 1/6。"""
    return P - (1 - P) / B1


def finals(h, t, w=W, debt=0.0):
    """正面押 h、反面押 t、到期要还 debt 时，正面和反面两种结果下的最终财富。"""
    cash = w - h - t
    return cash + h * float(1 + B1) - debt, cash + t * float(1 + B2) - debt


def interest(B):
    """借 B 块要付的利息：第 i 个 100 块（i = 1, 2, …）利率 i%。"""
    tot, i, left = 0.0, 1, B
    while left > 1e-12:
        x = min(100.0, left)
        tot += x * i / 100
        left -= x; i += 1
    return tot


def pv_wealth(B, w=W):
    """借 B 以后的“现值财富”：现金 W + B，减去到期要还的 B + 利息按无风险收益折现。"""
    return w + B - (B + interest(B)) * float(1 / (1 + RF))


def best(B, w=W, rule="kelly"):
    """借 B、押光所有现金时的最优分配。
    kelly：最终财富和“概率 ÷ 价格”成比例（两个结果下各是现值财富 × 1.25、× 0.9）。
    neutral：风险中性但不能违约，全部现值财富放在期望回报最高的正面上（反面结果正好还清）。
    返回 (正面押注, 反面押注, 正面最终财富, 反面最终财富)。"""
    pv = pv_wealth(B, w)
    debt = B + interest(B)
    if rule == "kelly":
        H, T = pv * float(P / PI_H), pv * float((1 - P) / PI_T)
    else:
        H, T = pv / float(PI_H), 0.0
    h, t = (H + debt) / float(1 + B1), (T + debt) / float(1 + B2)
    return h, t, H, T


def elog(H, T):
    return 0.5 * log(H) + 0.5 * log(T) if min(H, T) > 0 else -np.inf


def brute(rule="kelly", w=W, step=1.0, bmax=1000):
    """不用公式：对借款 B（每次 step 块）和正面押注 h 穷举（反面押注 = 剩下的全部现金），找目标最大的组合。"""
    bestv, arg = -np.inf, None
    for B in np.arange(0, bmax + 1e-9, 100.0 if step >= 100 else step):
        debt = B + interest(B)
        cash = w + B
        h = np.linspace(0, cash, 2001)
        t = cash - h
        H = h * float(1 + B1) - debt
        T = t * float(1 + B2) - debt
        if rule == "kelly":
            with np.errstate(divide="ignore", invalid="ignore"):
                val = np.where((H > 0) & (T > 0), 0.5 * np.log(np.maximum(H, 1e-300)) + 0.5 * np.log(np.maximum(T, 1e-300)), -np.inf)
        else:
            val = np.where((H >= -1e-9) & (T >= -1e-9), 0.5 * H + 0.5 * T, -np.inf)
        i = int(np.argmax(val))
        if val[i] > bestv:
            bestv, arg = val[i], (B, h[i], t[i], H[i], T[i])
    return bestv, arg


# ---------- 拓展 ----------

def brute_general(p=0.5, b1=1.5, b2=0.8, w=W, bmax=700, step=1.0, rule="kelly"):
    """拓展：正面概率 p、两个赌注的净赔率 b1、b2 任意；押注可以不押光（剩下的现金原样留着）。
    对借款（每 100 一档）、正面押注 h、反面押注 t 穷举，返回 (目标值, (借款, h, t, 正面结果, 反面结果))。"""
    bestv, arg = -np.inf, None
    for B in np.arange(0, bmax + 1e-9, 100.0):
        debt = B + interest(B)
        cash = w + B
        g = np.arange(0, cash + 1e-9, step)
        h, t = np.meshgrid(g, g, indexing="ij")
        ok = h + t <= cash + 1e-9
        left = cash - h - t
        H = left + h * (1 + b1) - debt
        T = left + t * (1 + b2) - debt
        if rule == "kelly":
            with np.errstate(divide="ignore", invalid="ignore"):
                val = np.where(ok & (H > 0) & (T > 0), p * np.log(np.maximum(H, 1e-300)) + (1 - p) * np.log(np.maximum(T, 1e-300)), -np.inf)
        else:
            val = np.where(ok & (H >= -1e-9) & (T >= -1e-9), p * H + (1 - p) * T, -np.inf)
        i = np.unravel_index(int(np.argmax(val)), val.shape)
        if val[i] > bestv:
            bestv, arg = float(val[i]), (float(B), float(h[i]), float(t[i]), float(H[i]), float(T[i]))
    return bestv, arg
