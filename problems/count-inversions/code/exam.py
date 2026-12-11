# 考场版：归并排序时顺便数，O(N log N)
def count_inversions(a):
    a = list(a)                                  # 不改调用者的数组

    def go(lo, hi):                              # 把 a[lo:hi] 排好序，返回其中的逆序对数
        if hi - lo < 2:
            return 0
        mid = (lo + hi) // 2
        c = go(lo, mid) + go(mid, hi)
        out, i = [], lo
        for j in range(mid, hi):                 # 右半边每拿一个数
            while i < mid and a[i] <= a[j]:      # 相等不算逆序，先拿左边
                out.append(a[i]); i += 1
            c += mid - i                         # 左边剩下的都比 a[j] 大
            out.append(a[j])
        out += a[i:mid]
        a[lo:hi] = out
        return c

    return go(0, len(a))
