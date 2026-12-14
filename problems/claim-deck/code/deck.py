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


# ---------- 追问①：猜错的牌拿走（不放回） ----------

from functools import lru_cache as _lru


@_lru(maxsize=None)
def removal_value(counts):
    """牌堆 counts = (n_1, …, n_5)。对手每轮挑一个数 k（可以随时换，也可以挑牌堆里没有的数），付 k，翻顶牌：
    对了结束；错了把翻出的牌拿走、洗牌、再猜。返回对手最少要付的期望（动态规划）。"""
    N = sum(counts)
    if N == 0:
        return 0.0
    best = float("inf")
    for k in range(1, 6):
        v = float(k)
        for j in range(5):
            if j != k - 1 and counts[j] > 0:
                t = list(counts); t[j] -= 1
                v += counts[j] / N * removal_value(tuple(t))
        best = min(best, v)
    return best


def _compositions(N, parts=5):
    if parts == 1:
        yield (N,)
        return
    for i in range(N + 1):
        for rest in _compositions(N - i, parts - 1):
            yield (i,) + rest


def best_removal(N):
    """N 张牌时让对手付最多的牌堆（穷举）。返回 (牌堆, 对手的期望付出)。"""
    best = max(_compositions(N), key=removal_value)
    return best, removal_value(best)


def static_removal_cost(counts, k):
    """对手一直猜 k 时的期望付出：不放回时第一张 k 出现的位置平均是 (N + 1)/(n_k + 1)。"""
    N = sum(counts)
    return k * (N + 1) / (counts[k - 1] + 1)


# ---------- 追问②：放回，但猜对的那一轮免费 ----------

def free_last_constant():
    """对手猜 k 时付 k × (猜错的次数) = k(1/p_k − 1)。拉平：p_k = k/(C + k)，Σ p_k = 1 解出 C ≈ 11.44。"""
    lo, hi = 1.0, 30.0
    for _ in range(200):
        mid = (lo + hi) / 2
        s = sum(k / (mid + k) for k in range(1, 6))
        lo, hi = (mid, hi) if s > 1 else (lo, mid)
    C = (lo + hi) / 2
    return C, [k / (C + k) for k in range(1, 6)]


# ---------- 拓展 ----------

def general_value(f, n=5):
    """拓展 1：claim k 时每轮付 f(k)，数字 1..n。按 p_k ∝ f(k) 拉平，对手付 Σ f(k)。返回 (比例, 对手付)。"""
    w = [F(f(k)) for k in range(1, n + 1)]
    s = sum(w)
    p = [x / s for x in w]
    return p, min(w[k] / p[k] for k in range(n))


def reverse_cost(counts):
    """拓展 2：猜对就继续、猜错就结束。对手 claim k 平均玩 1/(1 − p_k) 轮，付 k/(1 − p_k)。
    牌堆里没有的数：第一轮就猜错，只付 k。"""
    n = sum(counts.values())
    out = {}
    for k, c in counts.items():
        q = 1 - F(c, n)
        out[k] = F(k) / q if q > 0 else None
    return out


def reverse_value(counts):
    vals = [v for v in reverse_cost(counts).values() if v is not None]
    return min(vals)


def best_reverse(n):
    """n 张牌时穷举，拓展 2 的最优牌堆。"""
    best, arg = None, None
    for comp in _compositions(n):
        cnt = {k + 1: comp[k] for k in range(5)}
        v = reverse_value(cnt)
        if best is None or v > best:
            best, arg = v, comp
    return best, arg
