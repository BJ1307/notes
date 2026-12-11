# 考场版：最近 k 个数的平均（LeetCode 346）和方差，都是环形缓冲区，每次 O(1)
import math


class MovingAverage:
    def __init__(self, k):
        if k <= 0:
            raise ValueError("k must be positive")
        self.k, self.buf, self.i, self.n, self.s = k, [0.0] * k, 0, 0, 0.0

    def next(self, x):
        if self.n == self.k:
            self.s -= self.buf[self.i]            # 最老的出窗口
        else:
            self.n += 1                           # 不足 k 个时按实际个数平均
        self.buf[self.i] = x
        self.s += x
        self.i = (self.i + 1) % self.k
        return self.s / self.n


class SlidingVariance:
    def __init__(self, k):
        if k < 2:
            raise ValueError("k must be at least 2")
        self.k, self.buf, self.i, self.n, self.mean, self.m2 = k, [0.0] * k, 0, 0, 0.0, 0.0

    def push(self, x):
        if self.n < self.k:                       # 没满：Welford 加一个
            self.n += 1
            d = x - self.mean
            self.mean += d / self.n
            self.m2 += d * (x - self.mean)
        else:                                     # 满了：x 换掉最老的 o
            o = self.buf[self.i]
            m = self.mean + (x - o) / self.k
            self.m2 += (x - o) * (x - m + o - self.mean)
            self.mean = m
        self.buf[self.i] = x
        self.i = (self.i + 1) % self.k
        return max(self.m2, 0.0) / (self.n - 1) if self.n > 1 else math.nan
