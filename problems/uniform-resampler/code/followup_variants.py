"""追问页用到的几个变体，每个只在 UniformResampler 的基础上改一两处。

GrowingResampler  区间未知：两两合并、范围翻倍
DecayResampler    分布会漂移：每 half_life 个样本把所有计数减半
TargetResampler   目标分布是已知的 g，不是均匀
ProductResampler  二维、各维独立：每一维单独算留下概率再相乘
"""
import random

from uniform_resampler import UniformResampler


class GrowingResampler:
    """只知道左端点 lo。先假设区间是 [lo, lo + w0)；有样本落到右边界外，就把相邻两格合并、右边补空格，范围翻倍。
    ignore_empty=True 时，n_min 只看见过样本的格子：翻倍后超出真实区间的格子永远是空的，不能让它把 n_min 卡在 0。"""

    def __init__(self, lo, w0, k, ignore_empty=True, seed=None):
        if k % 2:
            raise ValueError("k 要是偶数")
        self.lo, self.hi, self.k = lo, lo + w0, k
        self.counts = [0] * k
        self.ignore_empty = ignore_empty
        self.rng = random.Random(seed)
        self.doublings = 0

    def _grow(self):
        c = self.counts
        self.counts = [c[2 * i] + c[2 * i + 1] for i in range(self.k // 2)] + [0] * (self.k // 2)
        self.hi = self.lo + 2 * (self.hi - self.lo)
        self.doublings += 1

    def offer(self, x):
        while x >= self.hi:
            self._grow()
        j = max(int((x - self.lo) / (self.hi - self.lo) * self.k), 0)
        self.counts[j] += 1
        pool = [c for c in self.counts if c > 0] if self.ignore_empty else self.counts
        return self.rng.random() < min(pool) / self.counts[j]


class DecayResampler(UniformResampler):
    """每 half_life 个样本把所有计数减半（用浮点数存计数）。为了清楚，每次直接求最小值。"""

    def __init__(self, lo, hi, k, half_life, seed=None):
        super().__init__(lo, hi, k, seed)
        self.counts = [0.0] * k
        self.n, self.half_life = 0, half_life

    def offer(self, x):
        self.n += 1
        if self.n % self.half_life == 0:
            self.counts = [c / 2 for c in self.counts]
        j = self._bin(x)
        self.counts[j] += 1
        return self.rng.random() < min(self.counts) / self.counts[j]


class TargetResampler(UniformResampler):
    """留下的样本服从已知的 g（按格子给出权重 g_j）：p_j = (g_j / n_j) * min_i (n_i / g_i)。"""

    def __init__(self, lo, hi, g, seed=None):
        super().__init__(lo, hi, len(g), seed)
        self.g = list(g)

    def offer(self, x):
        j = self._bin(x)
        self.counts[j] += 1
        scale = min(c / w for c, w in zip(self.counts, self.g))
        return self.rng.random() < self.g[j] / self.counts[j] * scale


class ProductResampler:
    """二维、各维独立时：每一维一套计数，留下概率是两维各自的 n_min / n_j 相乘。"""

    def __init__(self, k, seed=None):
        self.rx, self.ry = UniformResampler(0, 1, k), UniformResampler(0, 1, k)
        self.rng = random.Random(seed)

    def offer(self, x, y):
        p = 1.0
        for r, v in ((self.rx, x), (self.ry, y)):
            j = r._bin(v)
            r._increment(j)
            p *= r.min_count / r.counts[j]
        return self.rng.random() < p
