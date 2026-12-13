from bisect import bisect_right


def first_missing_scan(a):
    want = 1
    for x in a:
        if x == want:
            want += 1
        elif x > want:
            break
    return want


def first_missing_distinct(a):
    p = bisect_right(a, 0)
    lo, hi = p, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] == mid - p + 1:
            lo = mid + 1
        else:
            hi = mid
    return lo - p + 1


def first_missing_skip(a):
    i, want = bisect_right(a, 0), 1
    while i < len(a) and a[i] == want:
        i = bisect_right(a, want, i)
        want += 1
    return want
