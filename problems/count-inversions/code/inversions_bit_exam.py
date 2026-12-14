def count_inversions_bit(a):
    rank = {v: r for r, v in enumerate(sorted(set(a)), start=1)}   # 坐标压缩：值 -> 名次 1..m
    m = len(rank)
    tree = [0] * (m + 1)                          # 树状数组，下标 1..m
    c = 0
    for seen, v in enumerate(a):                  # seen = 之前已经放进去的个数
        i, s = rank[v], 0
        while i > 0:                              # 前缀和：之前出现过、值 <= v 的个数
            s += tree[i]; i -= i & -i
        c += seen - s                             # 之前出现过、值严格大于 v 的个数
        i = rank[v]
        while i <= m:                             # 把 v 放进去
            tree[i] += 1; i += i & -i
    return c


if __name__ == "__main__":
    print(count_inversions_bit([2, 4, 1, 3, 5]), count_inversions_bit([5, 3, 8, 1, 6, 2, 7, 4]))
