"""最近 k 个观测的方差，逐个数据流式更新。

SlidingVariance      精确：环形缓冲区存最近 k 个数，均值和 M2（离差平方和）每步 O(1) 更新
NaiveSlidingVariance 反例：维护和与平方和，数值上会灾难性抵消
EWVariance           近似：指数加权，O(1) 内存，没有硬窗口
BlockVariance        近似：每 b 个数压成一个摘要 (个数, 均值, M2)，存最近 k/b 个摘要，O(k/b) 内存
ExpHistVariance      近似：指数直方图（桶大小 1, 2, 4, ...，每种大小最多 c 个），O(c log(k/c)) 内存

方差都用样本方差（除以 n - 1）；不足 2 个数时返回 nan。
"""
import math
from collections import deque


def merge(a, b):
    """Chan 等人的合并公式：两组数各自的 (个数, 均值, M2) -> 合起来的 (个数, 均值, M2)。"""
    na, ma, Ma = a
    nb, mb, Mb = b
    n = na + nb
    if n == 0:
        return (0, 0.0, 0.0)
    d = mb - ma
    return (n, ma + d * nb / n, Ma + Mb + d * d * na * nb / n)


def sample_var(n, M2):
    return M2 / (n - 1) if n >= 2 else math.nan


class SlidingVariance:
    def __init__(self, k):
        self.k = k
        self.buf = [0.0] * k          # 环形缓冲区：最近 k 个原始数据
        self.head = 0                 # 下一个要写的位置（满了以后也是最老的那个数的位置）
        self.n = 0                    # 当前窗口里有几个数（<= k）
        self.shift = 0.0              # 参考值：内部只处理 x - shift，避免大数相减丢精度
        self.mean = 0.0               # 窗口里 (x - shift) 的均值
        self.M2 = 0.0                 # 窗口里的离差平方和 sum (x - 均值)^2（平移不改变它）

    def push(self, x):
        if self.n == 0:
            self.shift = x            # 第一个数当参考值
        y = x - self.shift
        if self.n < self.k:           # 窗口还没满：Welford 加一个数
            self.n += 1
            d = y - self.mean
            self.mean += d / self.n
            self.M2 += d * (y - self.mean)
        else:                         # 满了：新数 y 换掉最老的数 old
            old = self.buf[self.head] - self.shift
            new_mean = self.mean + (y - old) / self.k
            self.M2 += (y - old) * (y - new_mean + old - self.mean)
            self.mean = new_mean
            if self.M2 < 0:           # 舍入误差可能让它变成极小的负数
                self.M2 = 0.0
        self.buf[self.head] = x
        self.head = (self.head + 1) % self.k
        if self.n == self.k and self.head == 0:
            self._recompute()         # 每走完一圈从头算一次：清掉累积的舍入误差，并把参考值挪到当前均值
        return self.var

    def _recompute(self):
        self.shift += self.mean
        self.mean = sum(v - self.shift for v in self.buf) / self.k
        self.M2 = sum((v - self.shift - self.mean) ** 2 for v in self.buf)

    @property
    def var(self):
        return sample_var(self.n, self.M2)


class NaiveSlidingVariance:
    """反例：var = (Σx² − (Σx)²/n)/(n−1)。数很大、方差很小时，两项几乎相等，相减后有效数字全部丢光。"""
    def __init__(self, k):
        self.k, self.q, self.s, self.s2 = k, deque(), 0.0, 0.0

    def push(self, x):
        self.q.append(x); self.s += x; self.s2 += x * x
        if len(self.q) > self.k:
            o = self.q.popleft(); self.s -= o; self.s2 -= o * o
        n = len(self.q)
        return (self.s2 - self.s * self.s / n) / (n - 1) if n >= 2 else math.nan


class EWVariance:
    """指数加权：权重 alpha (1-alpha)^age。alpha = 2/(k+1) 时，权重的平均年龄 (1-alpha)/alpha = (k-1)/2，和长度 k 的窗口一样。"""
    def __init__(self, k=None, alpha=None):
        self.alpha = alpha if alpha is not None else 2.0 / (k + 1)
        self.mean = None
        self.var = math.nan

    def push(self, x):
        if self.mean is None:          # 第一个数：均值就是它，方差先记 0
            self.mean, self.var = x, 0.0
            return math.nan
        a = self.alpha
        d = x - self.mean
        self.mean += a * d
        self.var = (1 - a) * (self.var + a * d * d)
        return self.var


class BlockVariance:
    """每 b 个数压成一个摘要；窗口 = 最近 m = k // b 个完整块 + 正在填的块。
    覆盖的数在 k - b + 1 到 k 个之间：块对齐时精确，否则窗口最老的一端最多差 b - 1 个数。"""
    def __init__(self, k, b):
        assert k % b == 0
        self.b, self.m = b, k // b
        self.blocks = deque()          # 完整块的摘要 (个数, 均值, M2)，最老的在左
        self.cur = (0, 0.0, 0.0)       # 正在填的块

    def push(self, x):
        self.cur = merge(self.cur, (1, x, 0.0))
        if self.cur[0] == self.b:      # 块满了：存进去，必要时丢掉最老的块
            self.blocks.append(self.cur); self.cur = (0, 0.0, 0.0)
            if len(self.blocks) > self.m:
                self.blocks.popleft()
        return self.var

    @property
    def var(self):
        blocks = list(self.blocks)
        if self.cur[0] > 0 and len(blocks) == self.m:
            blocks = blocks[1:]        # 正在填的块里已经有数：丢掉最老的整块，让窗口不超过 k
        tot = self.cur
        for blk in blocks:
            tot = merge(tot, blk)
        return sample_var(tot[0], tot[2])


class ExpHistVariance:
    """指数直方图（DGIM 式）：每个桶是一段连续数据的摘要 (个数, 均值, M2, 最老那个数的时间)。
    新数进来是一个大小 1 的桶；同一大小的桶超过 c 个，就把最老的两个合并成大小翻倍的桶。
    桶的大小是 1, 2, 4, ...，桶数 O(c log(k/c))。只有最老的那个桶可能一半在窗口里、一半在窗口外：
    把它按"窗口内的个数"等比例缩小（假设它内部的均值、方差处处一样）。误差来自这一个桶，它最多约占窗口的 1/c。"""
    def __init__(self, k, c):
        self.k, self.c = k, c
        self.t = -1                    # 当前时间（第几个数，从 0 开始）
        self.buckets = deque()         # [个数, 均值, M2, 最老的时间]，最老的在左、最新的在右

    def push(self, x):
        self.t += 1
        self.buckets.append([1, x, 0.0, self.t])
        i, size = len(self.buckets) - 1, 1
        while True:                    # 从最新的一端往老的方向，逐个大小检查
            j = i
            while j >= 0 and self.buckets[j][0] == size:
                j -= 1
            if i - j <= self.c:        # 这一大小的桶不超过 c 个：停止
                break
            a, b = self.buckets[j + 1], self.buckets[j + 2]   # 这一大小里最老的两个
            n, m, M2 = merge(tuple(a[:3]), tuple(b[:3]))
            self.buckets[j + 1] = [n, m, M2, a[3]]
            del self.buckets[j + 2]
            i, size = j + 1, size * 2  # 合并出来的桶是下一个大小里最新的一个
        start = self.t - self.k + 1    # 窗口 = [start, t]
        while self.buckets and self.buckets[0][3] + self.buckets[0][0] - 1 < start:
            self.buckets.popleft()     # 整个桶都在窗口外
        return self.var

    @property
    def var(self):
        start = self.t - self.k + 1
        tot = (0, 0.0, 0.0)
        for idx, (n, m, M2, first) in enumerate(self.buckets):
            if idx == 0 and first < start:           # 跨窗口边界的最老桶：按比例缩小
                inside = first + n - start
                tot = merge(tot, (inside, m, M2 * inside / n))
            else:
                tot = merge(tot, (n, m, M2))
        return sample_var(tot[0], tot[2])

    def memory(self):
        return 4 * len(self.buckets)


if __name__ == "__main__":
    import random
    rng = random.Random(0)
    xs = [rng.gauss(0, 1) for _ in range(2000)]
    k = 100
    ex, ew, bl, eh = SlidingVariance(k), EWVariance(k), BlockVariance(k, 10), ExpHistVariance(k, 4)
    for x in xs:
        v = (ex.push(x), ew.push(x), bl.push(x), eh.push(x))
    print("精确 %.4f  指数加权 %.4f  分块 %.4f  指数直方图 %.4f（桶数 %d）" % (*v, len(eh.buckets)))
