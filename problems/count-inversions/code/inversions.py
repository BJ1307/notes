"""数逆序对：i < j 且 a[i] > a[j] 的下标对有多少个。

count_inversions        归并排序，边排序边数，O(n log n)（主解）
count_inversions_short  同一思路的考场短写法
count_inversions_bit    树状数组 + 坐标压缩，O(n log n)（另一种做法）
count_inversions_brute  两层循环，O(n^2)，只用来对拍
"""


def count_inversions(a):
    b = list(a)                       # 复制一份来排序，不改调用方的列表
    tmp = [None] * len(b)             # 合并时用的临时数组，只分配一次

    def rec(lo, hi):
        """把 b[lo:hi] 排好序，返回这一段内部的逆序对个数。"""
        if hi - lo <= 1:              # 0 个或 1 个元素：没有逆序对，本来就有序
            return 0
        mid = (lo + hi) // 2
        inv = rec(lo, mid) + rec(mid, hi)      # 两半各自内部的逆序对（递归完两半都已排好序）
        i, j, k = lo, mid, lo                  # i 扫左半，j 扫右半，k 是写入 tmp 的位置
        while i < mid and j < hi:
            if b[i] <= b[j]:                   # 左边的不比右边大：先放左边，不构成逆序
                tmp[k] = b[i]; i += 1
            else:                              # 右边的严格更小：它比左半剩下的 mid - i 个都小
                tmp[k] = b[j]; j += 1
                inv += mid - i
            k += 1
        tmp[k:hi] = b[i:mid] + b[j:hi]         # 剩下的一半直接接上（两段里至少有一段是空的）
        b[lo:hi] = tmp[lo:hi]                  # 写回，b[lo:hi] 现在有序
        return inv

    return rec(0, len(b))


def count_inversions_short(a):
    def go(a):                                 # 返回 (排好序的 a, a 里的逆序对数)
        if len(a) <= 1:
            return a, 0
        m = len(a) // 2
        L, x = go(a[:m])
        R, y = go(a[m:])
        out, i, c = [], 0, x + y
        for r in R:                            # 右半按从小到大处理
            while i < len(L) and L[i] <= r:    # 左半里不比 r 大的，先放进去
                out.append(L[i]); i += 1
            out.append(r)
            c += len(L) - i                    # 左半剩下的都比 r 大
        return out + L[i:], c
    return go(list(a))[1]


def count_inversions_bit(a):
    ranks = {v: r for r, v in enumerate(sorted(set(a)), start=1)}   # 坐标压缩：值 -> 1..m，保持大小顺序
    m = len(ranks)
    tree = [0] * (m + 1)              # 树状数组，下标从 1 开始；记录每个名次出现了几次
    inv = 0
    for seen, v in enumerate(a):      # seen = 已经放进树里的个数
        r = ranks[v]
        s, i = 0, r                   # 查询：已经出现过的数里，名次 <= r（即值 <= v）的有几个
        while i > 0:
            s += tree[i]
            i -= i & -i               # 去掉最低位的 1
        inv += seen - s               # 之前出现过、而且严格大于 v 的个数
        i = r                         # 更新：名次 r 出现次数加 1
        while i <= m:
            tree[i] += 1
            i += i & -i               # 加上最低位的 1
    return inv


def count_inversions_brute(a):
    n = len(a)
    return sum(a[i] > a[j] for i in range(n) for j in range(i + 1, n))


if __name__ == "__main__":
    for arr in ([2, 4, 1, 3, 5], [5, 4, 3, 2, 1], [1, 1, 1], []):
        print(arr, count_inversions(arr), count_inversions_short(arr), count_inversions_bit(arr), count_inversions_brute(arr))
