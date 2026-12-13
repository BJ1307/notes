"""有序（可能有重复）数组里最小的缺失正整数：对照答案、读取次数统计、跳跃搜索、对手论证用的例子。"""
from bisect import bisect_right

import numpy as np

import missingpos_exam as E


def brute(a):
    s = set(a)
    k = 1
    while k in s:
        k += 1
    return k


class Counted(list):
    """读一次元素记一次数，用来比较各种方法读了数组多少次。"""

    def __init__(self, xs):
        super().__init__(xs)
        self.reads = 0

    def __getitem__(self, i):
        self.reads += 1
        return list.__getitem__(self, i)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


def gallop_right(a, x, i):
    """从位置 i 开始找第一个大于 x 的位置：先按 1、2、4、8… 往前跳，再在最后一段里二分。"""
    n = len(a)
    if i >= n or a[i] > x:
        return i
    step, lo = 1, i
    while lo + step < n and a[lo + step] <= x:
        lo += step
        step *= 2
    hi = min(lo + step, n)            # a[lo] <= x，a[hi] > x 或 hi = n
    lo += 1
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] <= x:
            lo = mid + 1
        else:
            hi = mid
    return lo


def first_missing_gallop(a):
    i, want = bisect_right(a, 0), 1
    while i < len(a) and a[i] == want:
        i = gallop_right(a, want, i)
        want += 1
    return want


def reads(fn, a):
    c = Counted(a)
    if fn is E.first_missing_skip or fn is first_missing_gallop or fn is E.first_missing_distinct:
        # bisect 是 C 实现，绕过 __getitem__；这里换成纯 Python 的二分以便计数
        import missingpos_exam as M
        old = M.bisect_right
        M.bisect_right = py_bisect_right
        globals()["bisect_right"] = py_bisect_right
        try:
            ans = fn(c)
        finally:
            M.bisect_right = old
            globals()["bisect_right"] = old
    else:
        ans = fn(c)
    return ans, c.reads


def py_bisect_right(a, x, lo=0, hi=None):
    hi = len(a) if hi is None else hi
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] <= x:
            lo = mid + 1
        else:
            hi = mid
    return lo


def adversary_base(t):
    """1, 1, 2, 2, …, t, t：答案 t + 1。"""
    return [v for v in range(1, t + 1) for _ in range(2)]


def adversary_variant(t, j):
    """把第 j 对 (j, j) 换成 (j − 1, j + 1)：仍然有序，j 缺失，答案 j；和 base 只差两个位置。"""
    a = adversary_base(t)
    a[2 * j - 2], a[2 * j - 1] = j - 1, j + 1
    return a


def random_sorted(n, rng, low=-3, dup=3, gap_prob=0.0):
    """随机的有序数组：从 low 开始的连续整数，每个值重复 1 到 dup 次，以 gap_prob 的概率跳过一个值。"""
    out, v = [], low
    while len(out) < n:
        if rng.random() < gap_prob and v > 0:
            v += 1
            continue
        out += [v] * int(rng.integers(1, dup + 1))
        v += 1
    return out[:n]
