"""第 71 题：LeetCode 198 打家劫舍，以及量化里的推广——带权区间调度（选互不重叠的交易，总收益最大）。

  rob              f[i] = 前 i 家能拿到的最多钱 = max(f[i−1]（不偷第 i 家）, f[i−2] + nums[i]（偷）)，只用两个变量
  rob_choice       同样的 DP，再倒着走一遍找出偷了哪几家
  rob_brute        枚举所有"没有相邻"的子集（小 n 对照用）
  weighted_intervals  每个机会占一段时间 [开始, 结束)、有一个收益，选互不重叠的机会使总收益最大：
                   按结束时间排序，f[j] = max(f[j−1], w_j + f[p(j)])，p(j) 是结束不晚于 j 开始的最后一个，二分查找
"""
from bisect import bisect_right


def rob(nums):
    prev2, prev1 = 0, 0                 # f[i−2], f[i−1]
    for x in nums:
        prev2, prev1 = prev1, max(prev1, prev2 + x)
    return prev1


def rob_choice(nums):
    n = len(nums)
    f = [0] * (n + 1)                   # f[i]：前 i 家（下标 0..i−1）
    for i in range(1, n + 1):
        f[i] = max(f[i - 1], (f[i - 2] if i >= 2 else 0) + nums[i - 1])
    picked, i = [], n
    while i >= 1:                       # 倒着看：f[i] 如果等于 f[i−1]，说明第 i 家没偷
        if f[i] == f[i - 1]:
            i -= 1
        else:
            picked.append(i - 1)
            i -= 2
    return f[n], picked[::-1], f


def rob_brute(nums):
    n, best = len(nums), 0
    for mask in range(1 << n):
        if mask & (mask >> 1):          # 有两个相邻的 1
            continue
        best = max(best, sum(nums[i] for i in range(n) if mask >> i & 1))
    return best


def rob_circle(nums):
    """房子围成一圈（LeetCode 213）：第一家和最后一家也相邻。分两种情况各做一遍直线版。"""
    if len(nums) == 1:
        return nums[0]
    return max(rob(nums[1:]), rob(nums[:-1]))


def rob_circle_brute(nums):
    n, best = len(nums), 0
    for mask in range(1 << n):
        if mask & (mask >> 1) or (n > 1 and mask & 1 and mask >> (n - 1) & 1):
            continue
        best = max(best, sum(nums[i] for i in range(n) if mask >> i & 1))
    return best


def rob_gap(nums, k):
    """相邻 k 家之内只能偷一家（k = 2 就是原题）：f[i] = max(f[i-1], f[i-k] + nums[i])。"""
    f = [0] * (len(nums) + 1)
    for i in range(1, len(nums) + 1):
        f[i] = max(f[i - 1], (f[i - k] if i >= k else 0) + nums[i - 1])
    return f[-1]


def rob_gap_brute(nums, k):
    n, best = len(nums), 0
    for mask in range(1 << n):
        idx = [i for i in range(n) if mask >> i & 1]
        if all(b - a >= k for a, b in zip(idx, idx[1:])):
            best = max(best, sum(nums[i] for i in idx))
    return best


def weighted_intervals(jobs):
    """jobs：[(开始, 结束, 收益)]，区间是 [开始, 结束)。返回 (最大总收益, 选中的下标列表)。"""
    order = sorted(range(len(jobs)), key=lambda k: jobs[k][1])
    ends = [jobs[k][1] for k in order]
    f = [0] * (len(jobs) + 1)
    take = [False] * (len(jobs) + 1)
    prev = [0] * (len(jobs) + 1)
    for j in range(1, len(jobs) + 1):
        s, e, w = jobs[order[j - 1]]
        p = bisect_right(ends, s, 0, j - 1)        # 结束时间 ≤ s 的有几个
        prev[j] = p
        if w + f[p] > f[j - 1]:
            f[j], take[j] = w + f[p], True
        else:
            f[j] = f[j - 1]
    chosen, j = [], len(jobs)
    while j > 0:
        if take[j]:
            chosen.append(order[j - 1])
            j = prev[j]
        else:
            j -= 1
    return f[-1], sorted(chosen)


def weighted_brute(jobs):
    n, best = len(jobs), 0
    for mask in range(1 << n):
        sel = [jobs[i] for i in range(n) if mask >> i & 1]
        sel.sort()
        if all(a[1] <= b[0] for a, b in zip(sel, sel[1:])):
            best = max(best, sum(w for _, _, w in sel))
    return best


if __name__ == "__main__":
    print(rob([1, 2, 3, 1]), rob([2, 7, 9, 3, 1]))        # 4 12
    print(rob_choice([2, 7, 9, 3, 1])[:2])                # (12, [0, 2, 4])
    print(weighted_intervals([(0, 3, 5), (1, 4, 1), (3, 5, 4), (4, 7, 6), (5, 9, 5)]))
