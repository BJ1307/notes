"""Onsite 追问：Moving Average（数据流的移动平均）。

MovingAverage      最近 k 个数的平均（LeetCode 346）：环形缓冲区 + 累计和，每次 O(1)
TimeWindowMean     最近 T 时间内的平均（时间不等间隔）：双端队列存 (时间, 数)，均摊 O(1)
EMA                指数移动平均，O(1) 内存；按时间间隔衰减时用 α = 1 − exp(−Δt/τ)
window_means       一次性给一整个数组：前缀和，O(n)
"""
import math
from collections import deque


class MovingAverage:
    def __init__(self, k, resync=True):
        if k <= 0:
            raise ValueError("k must be positive")
        self.k = k
        self.buf = [0.0] * k      # 环形缓冲区
        self.i = 0                # 下一个写的位置（满了以后就是最老的数）
        self.n = 0                # 窗口里现有几个数（不足 k 时按实际个数平均）
        self.s = 0.0              # 窗口内的和
        self.resync = resync

    def next(self, x):
        if self.n == self.k:
            self.s -= self.buf[self.i]                    # 最老的数出窗口
        else:
            self.n += 1
        self.buf[self.i] = x
        self.s += x
        self.i = (self.i + 1) % self.k
        if self.resync and self.i == 0 and self.n == self.k:
            self.s = math.fsum(self.buf)                  # 每走完一圈重算一次：舍入误差不累积，均摊仍是 O(1)
        return self.s / self.n


class TimeWindowMean:
    def __init__(self, T):
        self.T = T
        self.q = deque()          # (时间, 数)，时间从旧到新
        self.s = 0.0

    def add(self, t, x):
        if self.q and t < self.q[-1][0]:
            raise ValueError("timestamps must be non-decreasing")
        self.q.append((t, x))
        self.s += x
        while self.q[0][0] <= t - self.T:                 # 窗口是 (t − T, t]
            self.s -= self.q.popleft()[1]
        return self.s / len(self.q)


class EMA:
    def __init__(self, tau):
        self.tau = tau            # 时间常数；半衰期 = τ · ln 2
        self.m = None
        self.t = None

    def add(self, t, x):
        if self.m is None:
            self.m, self.t = x, t                          # 第一个数直接当初值
        else:
            a = 1 - math.exp(-(t - self.t) / self.tau)     # 间隔越长，新数权重越大
            self.m += a * (x - self.m)
            self.t = t
        return self.m


def window_means(a, k):
    """整个数组的长度 k 滑动平均（只返回满窗口的），前缀和 O(n)。"""
    p = [0]
    for x in a:
        p.append(p[-1] + x)
    return [(p[i + k] - p[i]) / k for i in range(len(a) - k + 1)]


def drift_demo(n_big=50_000, n_small=50_000, k=1000, seed=0):
    """前一段是 1e12 量级的数（比如以美元计的成交额），后一段是 1 左右的数。
    只做“加新减旧”时，大数时期的舍入误差留在累计和里，大数全部出窗口以后也去不掉；每圈重算一次就清零。"""
    import numpy as np
    rng = np.random.default_rng(seed)
    x = np.r_[1e12 * (1 + 0.01 * rng.standard_normal(n_big)), 1 + 0.1 * rng.standard_normal(n_small)]
    a, b = MovingAverage(k, resync=False), MovingAverage(k, resync=True)
    exact = np.convolve(x, np.ones(k) / k, "valid")
    ea, eb = [], []
    for i, v in enumerate(x):
        ma, mb = a.next(v), b.next(v)
        if i >= k - 1:
            ea.append(abs(ma - exact[i - k + 1])); eb.append(abs(mb - exact[i - k + 1]))
    return x, np.array(ea), np.array(eb)


def overflow_demo(k=1000, vol=5_000_000):
    """成交量用 32 位整数求和：1000 个 500 万就超过 2³¹ − 1。"""
    import numpy as np
    v = np.full(k, vol, dtype=np.int32)
    return int(v.sum(dtype=np.int32)), int(v.sum(dtype=np.int64)), 2 ** 31 - 1
