def count_inversions(a):
    a = list(a)                                  # 复制一份：后面要把它排好序，不能改调用者的列表

    def go(lo, hi):                              # 把 a[lo:hi] 排好序，返回这一段内部的逆序对数
        if hi - lo < 2:
            return 0
        mid = (lo + hi) // 2
        c = go(lo, mid) + go(mid, hi)            # 两半各自内部的逆序对；之后两半都已有序
        out, i = [], lo
        for j in range(mid, hi):                 # 右半的数按从小到大一个个拿
            while i < mid and a[i] <= a[j]:      # 左半里不比 a[j] 大的先放（相等先放左边）
                out.append(a[i]); i += 1
            c += mid - i                         # 左半剩下的 mid - i 个都比 a[j] 大
            out.append(a[j])
        out += a[i:mid]                          # 左半没放完的接在最后
        a[lo:hi] = out
        return c

    return go(0, len(a))


if __name__ == "__main__":
    print(count_inversions([2, 4, 1, 3, 5]), count_inversions([5, 3, 8, 1, 6, 2, 7, 4]))
