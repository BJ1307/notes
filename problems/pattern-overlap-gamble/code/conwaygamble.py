"""Conway 的重叠公式：E[T_W] = Σ_{前缀 = 后缀} 1/P(前缀)；用赌徒（鞅）论证；和状态方程互相核对。只用来核对页面里的推导。"""
from fractions import Fraction as F
from itertools import product


def overlaps(w):
    """所有 k（1 ≤ k ≤ L），使 w 的前 k 个字母 = 后 k 个字母。k = L 总是成立。"""
    return [k for k in range(1, len(w) + 1) if w[:k] == w[-k:]]


def conway_expected(w, probs=None):
    """E[T_W] = Σ_{k ∈ overlaps} 1/P(前 k 个字母)。probs 是每个字母的概率，默认等可能。"""
    letters = sorted(set(w)) if probs is None else list(probs)
    if probs is None:
        probs = {c: F(1, 2) for c in "HT"} if set(w) <= {"H", "T"} else {c: F(1, len(letters)) for c in letters}
    total = F(0)
    for k in overlaps(w):
        p = F(1)
        for c in w[:k]:
            p *= probs[c]
        total += 1 / p
    return total


def gamblers(flips, w):
    """赌徒过程：第 t 次抛之前来一个新赌徒，带 1 块钱，依次押 w 的字母（公平赔率，全部押上）。
    返回 (停止时刻 T, 每个赌徒在 T 时的钱, 每个赌徒每一步的钱的轨迹)。"""
    L = len(w)
    wealth, paths = [], []
    for t, c in enumerate(flips):
        wealth.append(1)
        paths.append([None] * t + [1])
        for g in range(len(wealth)):
            if g == t and wealth[g] == 1 or (g < t and wealth[g] > 0):
                pos = t - g
                if pos < L and wealth[g] > 0:
                    wealth[g] = wealth[g] * 2 if c == w[pos] else 0
            if g < t:
                paths[g].append(wealth[g])
        paths[t][-1] = wealth[t]
        if flips[: t + 1].endswith(w):
            return t + 1, wealth, paths
    return None, wealth, paths


def expected_by_states(w):
    """独立地用状态方程算一遍（KMP 自动机 + 线性方程），用来核对公式。"""
    L = len(w)

    def step(s, c):
        x = w[:s] + c
        for k in range(min(len(x), L), -1, -1):
            if x.endswith(w[:k]):
                return k
        return 0

    A = [[F(0)] * L for _ in range(L)]
    b = [F(1)] * L
    for s in range(L):
        A[s][s] += 1
        for c in "HT":
            n = step(s, c)
            if n < L:
                A[s][n] -= F(1, 2)
    for i in range(L):
        piv = next(r for r in range(i, L) if A[r][i] != 0)
        A[i], A[piv] = A[piv], A[i]
        b[i], b[piv] = b[piv], b[i]
        for r in range(L):
            if r != i and A[r][i] != 0:
                f = A[r][i] / A[i][i]
                A[r] = [x - f * y for x, y in zip(A[r], A[i])]
                b[r] -= f * b[i]
    return b[0] / A[0][0]


def all_patterns(L):
    return ["".join(t) for t in product("HT", repeat=L)]
