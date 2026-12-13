from bisect import bisect_left


def to_pairs(arr):
    idx = [i for i, v in enumerate(arr) if v != 0]
    return idx, [arr[i] for i in idx]


def to_dict(arr):
    return {i: v for i, v in enumerate(arr) if v != 0}


def dot_merge(a, b):
    (ia, va), (ib, vb) = a, b
    i = j = 0
    s = 0.0
    while i < len(ia) and j < len(ib):
        if ia[i] == ib[j]:
            s += va[i] * vb[j]
            i += 1
            j += 1
        elif ia[i] < ib[j]:
            i += 1
        else:
            j += 1
    return s


def dot_dict(da, db):
    if len(da) > len(db):
        da, db = db, da
    return sum(v * db.get(i, 0.0) for i, v in da.items())


def dot_search(a, b):
    if len(a[0]) > len(b[0]):
        a, b = b, a
    (ia, va), (ib, vb) = a, b
    s, lo = 0.0, 0
    for i, v in zip(ia, va):
        lo = bisect_left(ib, i, lo)
        if lo == len(ib):
            break
        if ib[lo] == i:
            s += v * vb[lo]
    return s
