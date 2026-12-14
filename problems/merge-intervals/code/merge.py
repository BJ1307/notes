"""第 72 题：LeetCode 56 合并区间，以及两个量化里常用的推广。

  merge          按开始时间排序，从左往右扫：和上一段重叠（开始 ≤ 上一段的结束）就延长，否则开一段新的
  merge_brute    反复找任意两段重叠的合并，直到没有可合并的（对照用）
  gaps           合并后，在 [lo, hi] 里没被覆盖的空隙（例如数据缺失的时间段）
  max_overlap    扫描线：同一时刻最多有几段重叠（例如最多同时有几笔持仓 / 挂单）
区间都是闭区间 [s, e]，和 LeetCode 一样：[1, 4] 和 [4, 5] 算重叠。
"""


def merge(iv):
    out = []
    for s, e in sorted(iv):                   # 按开始时间排序（开始相同按结束）
        if out and s <= out[-1][1]:           # 和最后一段重叠或相接
            out[-1][1] = max(out[-1][1], e)   # 延长（注意要取 max：可能被完全包含）
        else:
            out.append([s, e])
    return out


def merge_brute(iv):
    cur = [list(x) for x in iv]
    changed = True
    while changed:
        changed = False
        for i in range(len(cur)):
            for j in range(i + 1, len(cur)):
                a, b = cur[i], cur[j]
                if a[0] <= b[1] and b[0] <= a[1]:          # 两段有公共点
                    cur[i] = [min(a[0], b[0]), max(a[1], b[1])]
                    cur.pop(j)
                    changed = True
                    break
            if changed:
                break
    return sorted(cur)


def gaps(iv, lo, hi):
    """[lo, hi] 里没被任何区间覆盖的部分（开区间的端点按闭区间处理）。"""
    out, cur = [], lo
    for s, e in merge(iv):
        if e < lo or s > hi:
            continue
        if s > cur:
            out.append([cur, s])
        cur = max(cur, e)
    if cur < hi:
        out.append([cur, hi])
    return out


def max_overlap(iv):
    """扫描线：开始 +1，结束 −1；同一时刻先处理开始（闭区间相接也算重叠）。返回 (最多重叠数, 发生的时刻)。"""
    ev = sorted([(s, -1) for s, _ in iv] + [(e, 1) for _, e in iv])   # −1 排在 +1 前面：同一时刻先开始
    best, at, cur = 0, None, 0
    for t, kind in ev:
        cur += 1 if kind == -1 else -1
        if cur > best:
            best, at = cur, t
    return best, at


def insert_interval(iv, new):
    """LeetCode 57：iv 已经按开始排好、互不重叠，插入 new 后保持这个性质。一次扫描 O(n)。"""
    s, e = new
    left = [x for x in iv if x[1] < s]          # 完全在 new 左边
    right = [x for x in iv if x[0] > e]         # 完全在 new 右边
    mid = [x for x in iv if not (x[1] < s or x[0] > e)]   # 和 new 有公共点
    if mid:
        s, e = min(s, mid[0][0]), max(e, mid[-1][1])
    return left + [[s, e]] + right


def min_removals(iv):
    """LeetCode 435：最少删掉几个区间，剩下的两两不重叠（端点相接不算重叠）。按结束时间贪心，留下最多的。"""
    kept, end = 0, -float("inf")
    for s, e in sorted(iv, key=lambda x: (x[1], x[0])):   # 按结束排序；结束相同时开始早的在前
        if s >= end:                            # 和上一个留下的不重叠
            kept, end = kept + 1, e
    return len(iv) - kept


def min_removals_brute(iv):
    n, best = len(iv), 0
    for mask in range(1 << n):
        sel = sorted(iv[i] for i in range(n) if mask >> i & 1)
        if all(a[1] <= b[0] for a, b in zip(sel, sel[1:])):
            best = max(best, len(sel))
    return n - best


def random_intervals(n, seed, span=40, max_len=8):
    import random
    r = random.Random(seed)
    out = []
    for _ in range(n):
        s = r.randint(0, span)
        out.append([s, s + r.randint(0, max_len)])
    return out


if __name__ == "__main__":
    print(merge([[1, 3], [2, 6], [8, 10], [15, 18]]))   # [[1, 6], [8, 10], [15, 18]]
    print(merge([[1, 4], [4, 5]]))                      # [[1, 5]]
    print(gaps([[1, 3], [2, 6], [8, 10]], 0, 12))       # [[0, 1], [6, 8], [10, 12]]
    print(max_overlap([[1, 3], [2, 6], [8, 10], [2, 4]]))  # (3, 2)
