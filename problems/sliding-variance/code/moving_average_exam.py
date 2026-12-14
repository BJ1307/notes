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


if __name__ == "__main__":
    m = MovingAverage(3)
    print([m.next(x) for x in [1, 2, 3, 4, 5]])
