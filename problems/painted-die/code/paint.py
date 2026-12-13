"""在空白骰子上画点（第 160 题）：6 个面一共画 S 个点（面可以是 0），反复掷、把点数加起来，
正好加到 10 赢，超过 10 输。点数为 0 的面等于“这次不算”，所以只有非零的面重要，而且它们等可能。
纸笔结论：8 个点画成 2、2、2、2 必赢；画成 8 或 4、4 必超过；除此之外最难打中 10 的是 5、3（概率 1/4）；
21 个点画成 10、10、1，赢的概率 2/3 + 3⁻¹⁰。代码只用来核对。"""
from fractions import Fraction as F
from functools import lru_cache


def partitions(total, k=6, maxv=None):
    """把 total 分成至多 k 个非负整数（不计顺序），从大到小排列。"""
    if maxv is None:
        maxv = total
    if k == 0:
        if total == 0:
            yield ()
        return
    for v in range(min(maxv, total), -1, -1):
        for rest in partitions(total - v, k - 1, v):
            yield (v,) + rest


def p_hit(faces, target=10):
    """从 0 出发正好加到 target 的概率。f(s) = 非零面上 f(s + v) 的平均，f(target) = 1，超过为 0。"""
    nz = [v for v in faces if v > 0]
    m = len(nz)

    @lru_cache(maxsize=None)
    def f(s):
        if s == target:
            return F(1)
        if s > target:
            return F(0)
        return sum(f(s + v) for v in nz) / m

    return f(0)


def table(total):
    """所有画法和打中 10 的概率，按概率从小到大。"""
    seen = set()
    rows = []
    for p in partitions(total):
        key = tuple(v for v in p if v > 0)
        if key in seen:
            continue
        seen.add(key)
        rows.append((p_hit(key), key))
    rows.sort()
    return rows


def guaranteed_hit(total):
    return [k for pr, k in table(total) if pr == 1]


def guaranteed_miss(total):
    return [k for pr, k in table(total) if pr == 0]


def min_positive(total):
    pos = [(pr, k) for pr, k in table(total) if pr > 0]
    return pos[0]


def best(total):
    return table(total)[-1]
