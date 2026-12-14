def floors_covered(d, k):
    f = [0] * (k + 1)
    for _ in range(d):
        for j in range(k, 0, -1):
            f[j] = f[j] + f[j - 1] + 1
    return f[k]


def min_drops(k, n):
    d = 0
    while floors_covered(d, k) < n:
        d += 1
    return d


def next_floor(lo, k, d):
    return lo + floors_covered(d - 1, k - 1) + 1
