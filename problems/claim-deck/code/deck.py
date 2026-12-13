"""用 1–5 的卡组牌堆（第 182 题）。卡片无限供应，你组一个牌堆；每轮有放回地抽一张。
对手知道牌堆的组成，每轮 claim 一个数 k 并付给你 k 元；抽到的正好是 k 就结束，否则继续。
对手 claim k 的期望总付出 = k × (平均轮数) = k/p_k。你要让对手最好的选择 min_k k/p_k 最大。
纸笔结论：p_k ∝ k（比如 1、2、2、3、3、3、4×4、5×5 共 15 张），对手不管 claim 什么都付 15。代码只用来核对。"""
from fractions import Fraction as F


def opponent_cost(counts):
    """counts[k] = 写 k 的张数（k = 1..5）。对手 claim k 的期望总付出 k·n/counts[k]；没有这种牌时永远结束不了（无穷）。"""
    n = sum(counts.values())
    return {k: (F(k * n, c) if c > 0 else None) for k, c in counts.items()}


def value(counts):
    """对手挑付得最少的那个。"""
    vals = [v for v in opponent_cost(counts).values() if v is not None]
    return min(vals)


def proportional(scale=1):
    return {k: k * scale for k in range(1, 6)}


def best_with_size(n):
    """牌堆正好 n 张时的最优：枚举每种牌的张数（n 不大时可以全部枚举）。"""
    best, arg = None, None

    def rec(k, left, cur):
        nonlocal best, arg
        if k == 5:
            cur[5] = left
            v = value({j: cur[j] for j in range(1, 6)})
            if best is None or v > best:
                best, arg = v, dict(cur)
            return
        for c in range(0, left + 1):
            cur[k] = c
            rec(k + 1, left - c, cur)

    rec(1, n, {})
    return best, arg


def upper_bound():
    """Σ p_k = 1 ⇒ 存在 k 使 k/p_k ≤ Σ k = 15（否则 p_k < k/15，加起来 < 1）。"""
    return sum(range(1, 6))
