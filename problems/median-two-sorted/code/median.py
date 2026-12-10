"""第 42 题：两个有序数组合并后的中位数，用二分查找。

主方法：在较短的数组 a 上二分"切口位置" i，另一个数组的切口 j = half − i，
让两个数组切口左边的元素合起来正好是"较小的一半"。时间 O(log min(m, n))，额外空间 O(1)。
"""
from bisect import bisect_right
from math import inf


def brute(a, b):
    """对照用的暴力：合并、排序、取中间。O((m+n) log(m+n))。"""
    c = sorted(a + b)
    n = len(c)
    if n == 0:
        raise ValueError("两个数组都为空，中位数没有定义")
    return float(c[n // 2]) if n % 2 else (c[n // 2 - 1] + c[n // 2]) / 2


def median_partition(a, b, trace=None):
    """二分切口。trace 是一个列表时，把每一步的状态追加进去，方便画表。"""
    if len(a) > len(b):                      # 保证 a 是较短的那个：这样 j 一定落在 [0, n] 里
        a, b = b, a
    m, n = len(a), len(b)
    if m + n == 0:
        raise ValueError("两个数组都为空，中位数没有定义")
    half = (m + n + 1) // 2                  # 左半边的元素个数；总数为奇数时左边多一个
    lo, hi = 0, m                            # i 的取值范围是 0..m（可以一个都不取，也可以全取）
    while lo <= hi:
        lo0, hi0 = lo, hi                    # 记下这一步开始时的区间（只给 trace 用）
        i = (lo + hi) // 2                   # a 里取前 i 个
        j = half - i                         # b 里取前 j 个，凑够 half 个
        a_left = a[i - 1] if i > 0 else -inf     # a 切口左边的最后一个；没有就当作 −∞
        a_right = a[i] if i < m else inf          # a 切口右边的第一个；没有就当作 +∞
        b_left = b[j - 1] if j > 0 else -inf
        b_right = b[j] if j < n else inf
        if a_left > b_right:                 # a 取多了：a 左边有个数比 b 右边的还大
            action = "a 取多了 → hi = i − 1"
            hi = i - 1
        elif b_left > a_right:               # a 取少了：b 左边有个数比 a 右边的还大
            action = "a 取少了 → lo = i + 1"
            lo = i + 1
        else:                                # 两个条件都满足：左边每个数 ≤ 右边每个数
            action = "找到了"
        if trace is not None:
            trace.append(dict(lo=lo0, hi=hi0, i=i, j=j,
                              a_left=a_left, a_right=a_right, b_left=b_left, b_right=b_right, action=action))
        if action == "找到了":
            left_max = max(a_left, b_left)               # 左半边的最大值
            if (m + n) % 2 == 1:
                return float(left_max)                   # 奇数：左半边多一个，它就是中位数
            right_min = min(a_right, b_right)            # 右半边的最小值
            return (left_max + right_min) / 2            # 偶数：中间两个数的平均
    raise AssertionError("输入没有排好序时才会走到这里")


def predicates(a, b):
    """把每个切口位置 i 的两个条件都列出来，用来看"单调性"：P(i) 先真后假，Q(i) 先假后真。

    P(i)：a[i−1] ≤ b[j]（a 没取多）；Q(i)：b[j−1] ≤ a[i]（a 没取少）。返回 (i, j, P, Q) 的列表。
    """
    if len(a) > len(b):
        a, b = b, a
    m, n = len(a), len(b)
    half = (m + n + 1) // 2
    rows = []
    for i in range(m + 1):
        j = half - i
        al = a[i - 1] if i > 0 else -inf
        ar = a[i] if i < m else inf
        bl = b[j - 1] if j > 0 else -inf
        br = b[j] if j < n else inf
        rows.append((i, j, al <= br, bl <= ar))
    return rows


def kth(a, b, k):
    """两个有序数组合起来第 k 小的数（k 从 1 开始）。每次比较两边第 k/2 个，扔掉较小那边的前 k/2 个。

    O(log k) 次比较。用下标 ia、ib 表示"已经扔掉的个数"，不复制数组。
    """
    ia = ib = 0
    while True:
        if ia == len(a):                     # a 扔光了：答案在 b 里
            return b[ib + k - 1]
        if ib == len(b):
            return a[ia + k - 1]
        if k == 1:                           # 只剩第 1 小：两边开头较小的那个
            return min(a[ia], b[ib])
        step = k // 2
        na = min(ia + step, len(a)) - 1      # a 这边看第 step 个（不够就看最后一个）
        nb = min(ib + step, len(b)) - 1
        if a[na] <= b[nb]:                   # a[na] 以及它前面的都不可能是第 k 小（证明见页面）
            k -= na - ia + 1
            ia = na + 1
        else:
            k -= nb - ib + 1
            ib = nb + 1


def median_kth(a, b):
    """用 kth 求中位数：奇数取第 (N+1)/2 小，偶数取第 N/2 和 N/2+1 小的平均。"""
    n = len(a) + len(b)
    if n % 2:
        return float(kth(a, b, n // 2 + 1))
    return (kth(a, b, n // 2) + kth(a, b, n // 2 + 1)) / 2


def kth_by_value(a, b, k):
    """整数数组专用：在"数值"上二分，找最小的 v 使得 ≤ v 的元素个数 ≥ k。O(log(值域)·log(m+n))。"""
    lo = min(a[0] if a else b[0], b[0] if b else a[0])
    hi = max(a[-1] if a else b[-1], b[-1] if b else a[-1])
    while lo < hi:
        mid = (lo + hi) // 2                                  # Python 的 // 向下取整，负数也对
        if bisect_right(a, mid) + bisect_right(b, mid) >= k:  # bisect_right = ≤ mid 的元素个数
            hi = mid
        else:
            lo = mid + 1
    return lo


def median_by_value(a, b):
    n = len(a) + len(b)
    if n % 2:
        return float(kth_by_value(a, b, n // 2 + 1))
    return (kth_by_value(a, b, n // 2) + kth_by_value(a, b, n // 2 + 1)) / 2


def median_wrong_long(a, b):
    """常见错误：不交换，直接在较长的数组上二分。

    j = half − i 可能小于 0 或大于 n。Python 里 b[−1] 是合法的（取最后一个），所以不会报错，
    而是悄悄地拿错的数来比较；j > n 时 b[j − 1] 会抛 IndexError。
    """
    m, n = len(a), len(b)
    half = (m + n + 1) // 2
    lo, hi = 0, m
    while lo <= hi:
        i = (lo + hi) // 2
        j = half - i
        a_left = a[i - 1] if i > 0 else -inf
        a_right = a[i] if i < m else inf
        b_left = b[j - 1] if j > 0 else -inf
        b_right = b[j] if j < n else inf
        if a_left > b_right:
            hi = i - 1
        elif b_left > a_right:
            lo = i + 1
        else:
            left_max = max(a_left, b_left)
            return float(left_max) if (m + n) % 2 else (left_max + min(a_right, b_right)) / 2
    return "循环结束也没找到"


def median_variant(a, b, swap=True, hi_m=True, half_plus1=True, int_avg=False, max_iter=200):
    """带"开关"的版本：每个开关关掉一处细节，用来统计常见写错的后果。

    swap=False：不交换，在 a 上二分（a 可能更长）
    hi_m=False：初始 hi 写成 m − 1（漏掉"a 全取"这个切口）
    half_plus1=False：左半边个数写成 (m+n)//2，总数为奇数时左边比右边少一个，却仍然取左边最大值
    int_avg=True：偶数时用整数除法 (l + r) // 2
    返回中位数，或者描述出了什么错的字符串。
    """
    if swap and len(a) > len(b):
        a, b = b, a
    m, n = len(a), len(b)
    half = (m + n + 1) // 2 if half_plus1 else (m + n) // 2
    lo, hi = 0, (m if hi_m else m - 1)
    it = 0
    while lo <= hi:
        it += 1
        if it > max_iter:
            return "死循环"
        i = (lo + hi) // 2
        j = half - i
        try:
            a_left = a[i - 1] if i > 0 else -inf
            a_right = a[i] if i < m else inf
            b_left = b[j - 1] if j > 0 else -inf
            b_right = b[j] if j < n else inf
        except IndexError:
            return "下标越界"
        if a_left > b_right:
            hi = i - 1
        elif b_left > a_right:
            lo = i + 1
        else:
            left_max = max(a_left, b_left)
            if (m + n) % 2:
                return float(left_max)
            right = min(a_right, b_right)
            return float((left_max + right) // 2) if int_avg else (left_max + right) / 2
    return "没找到切口"


if __name__ == "__main__":
    tr = []
    print(median_partition([1, 3, 8, 9, 15], [7, 11, 18, 19, 21, 25], tr))
    for t in tr:
        print(t)
