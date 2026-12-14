"""拓展：删除一个数（反向 Welford）、多机合并。"""
import math


def remove_one(n, mean, M2, x):
    """从 n 个数的摘要 (n, mean, M2) 里删掉其中的一个数 x，返回 n - 1 个数的摘要。"""
    if n == 1:
        return 0, 0.0, 0.0
    m = mean - (x - mean) / (n - 1)
    return n - 1, m, max(M2 - (x - mean) * (x - m), 0.0)


def add_one(n, mean, M2, x):
    n += 1
    d = x - mean
    mean += d / n
    return n, mean, M2 + d * (x - mean)


def summary(xs):
    n = len(xs)
    m = math.fsum(xs) / n
    return n, m, math.fsum((v - m) ** 2 for v in xs)
