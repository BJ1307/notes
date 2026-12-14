"""拓展：随机排列的逆序对分布、Kendall tau、a[i] > 2a[j] 的对、每个位置右边比它小的个数、自底向上的归并。"""
from itertools import permutations
from fractions import Fraction


def perm_inversion_moments(n):
    """枚举 n 个数的全部排列，返回逆序对个数的精确均值和方差（Fraction）。"""
    xs = []
    for p in permutations(range(n)):
        xs.append(sum(p[i] > p[j] for i in range(n) for j in range(i + 1, n)))
    N = len(xs)
    mean = Fraction(sum(xs), N)
    var = Fraction(sum(x * x for x in xs), N) - mean * mean
    return mean, var


def kendall_tau(x, y):
    """没有并列时的 Kendall tau：按 x 排序后，y 的逆序对就是不一致的对数 D，tau = 1 - 4D / (n(n-1))。"""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from inversions_exam import count_inversions
    n = len(x)
    y_by_x = [yy for _, yy in sorted(zip(x, y))]
    D = count_inversions(y_by_x)
    return 1 - 4 * D / (n * (n - 1)), D


def reverse_pairs(a):
    """i < j 且 a[i] > 2 a[j] 的对数（LeetCode 493）：先用两个指针单独数，再正常合并。"""
    a = list(a)

    def go(lo, hi):
        if hi - lo < 2:
            return 0
        mid = (lo + hi) // 2
        c = go(lo, mid) + go(mid, hi)
        i = lo
        for j in range(mid, hi):                 # 对每个右半的 a[j]，左半满足 a[i] > 2a[j] 的是一段后缀
            while i < mid and a[i] <= 2 * a[j]:
                i += 1
            c += mid - i
        a[lo:hi] = sorted(a[lo:hi])              # 合并（这里偷懒用 sorted，考场上照常写合并）
        return c

    return go(0, len(a))


def count_smaller_right(a):
    """每个位置 i：右边有几个严格比 a[i] 小（LeetCode 315）。从右往左扫，树状数组查“名次 < r 的个数”。"""
    rank = {v: r for r, v in enumerate(sorted(set(a)), start=1)}
    m = len(rank)
    tree = [0] * (m + 1)
    out = [0] * len(a)
    for idx in range(len(a) - 1, -1, -1):
        i, s = rank[a[idx]] - 1, 0
        while i > 0:
            s += tree[i]; i -= i & -i
        out[idx] = s
        i = rank[a[idx]]
        while i <= m:
            tree[i] += 1; i += i & -i
    return out


def count_inversions_bottom_up(a):
    """不用递归：先合并长度 1 的块，再合并长度 2 的块，依此类推。"""
    a = list(a)
    n, width, c = len(a), 1, 0
    while width < n:
        for lo in range(0, n, 2 * width):
            mid, hi = min(lo + width, n), min(lo + 2 * width, n)
            out, i = [], lo
            for j in range(mid, hi):
                while i < mid and a[i] <= a[j]:
                    out.append(a[i]); i += 1
                c += mid - i
                out.append(a[j])
            out += a[i:mid]
            a[lo:hi] = out
        width *= 2
    return c


def brute(a, cond=lambda x, y: x > y):
    n = len(a)
    return sum(cond(a[i], a[j]) for i in range(n) for j in range(i + 1, n))
