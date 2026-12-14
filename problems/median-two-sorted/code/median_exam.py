from math import inf


def median_two(a, b):
    if len(a) > len(b):
        a, b = b, a                                   # 在短的数组上二分
    m, n = len(a), len(b)
    half = (m + n + 1) // 2                           # 左半边的个数
    lo, hi = 0, m
    while lo <= hi:
        i = (lo + hi) // 2                            # a 出 i 个
        j = half - i                                  # b 出 j 个
        al = a[i - 1] if i > 0 else -inf
        ar = a[i] if i < m else inf
        bl = b[j - 1] if j > 0 else -inf
        br = b[j] if j < n else inf
        if al > br:
            hi = i - 1                                # a 取多了
        elif bl > ar:
            lo = i + 1                                # a 取少了
        elif (m + n) % 2:
            return max(al, bl)
        else:
            return (max(al, bl) + min(ar, br)) / 2


if __name__ == "__main__":
    print(median_two([1, 3, 8], [2, 4, 5, 9, 10]))
    print(median_two([2, 5, 9, 12, 14, 20, 23, 27], [1, 4, 6, 7, 8, 10, 11, 13, 16]))
    print(median_two([], [5]))
