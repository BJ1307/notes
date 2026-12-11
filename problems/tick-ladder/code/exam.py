# 考场版：价格先换成整数单位（比如 0.001 元 = 1）；lo[i] 是第 i 个区间的下限，tick[i] 是它的价位，hi 是最高价
from bisect import bisect_right


class Ladder:
    def __init__(self, lo, tick, hi):
        self.lo, self.tick, self.c = lo, tick, [0]
        for i in range(len(lo) - 1):                   # c[i]：区间 i 的下限是第几个价位
            self.c.append(self.c[-1] + (lo[i + 1] - lo[i]) // tick[i])
        self.top = self.c[-1] + (hi - lo[-1]) // tick[-1]   # 最高价的序号
        self.hi = hi

    def idx(self, p):                                  # 合法价格 → 序号
        if not self.lo[0] <= p <= self.hi:
            raise ValueError("price out of range")
        s = bisect_right(self.lo, p) - 1               # 边界价格算上面那个区间
        q, r = divmod(p - self.lo[s], self.tick[s])
        if r:
            raise ValueError("not on the price grid")
        return self.c[s] + q

    def price(self, k):                                # 序号 → 价格
        if not 0 <= k <= self.top:
            raise ValueError("off the ladder")
        s = bisect_right(self.c, k) - 1
        return self.lo[s] + (k - self.c[s]) * self.tick[s]

    def move(self, p, n):
        return self.price(self.idx(p) + n)

    def count(self, p, q):                             # 含两端
        return abs(self.idx(p) - self.idx(q)) + 1
