# 考场版：6 个距离平方排序，必须是“4 个相等的边 s、2 个相等的对角线 2s”，且 s > 0
from itertools import combinations


def is_square(p):                                     # 整数坐标：完全精确
    d = sorted((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 for a, b in combinations(p, 2))
    return d[0] > 0 and d[0] == d[3] and d[4] == d[5] == 2 * d[0]


def is_square_float(p, rel=1e-9):                     # 浮点坐标：按边长的相对误差比较
    d = sorted((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 for a, b in combinations(p, 2))
    close = lambda u, v: abs(u - v) <= rel * max(abs(u), abs(v))
    return d[0] > 0 and close(d[0], d[3]) and close(d[4], d[5]) and close(d[4], 2 * d[0])
