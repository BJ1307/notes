from bisect import bisect_right


class Ladder:
    def __init__(self, lo, tick, hi):
        self.lo, self.tick, self.hi = lo, tick, hi
        self.c = [0]                                   # c[i]：区间 i 的下限是第几号
        for i in range(len(lo)):
            end = lo[i + 1] if i + 1 < len(lo) else hi
            if tick[i] <= 0 or end <= lo[i] or (end - lo[i]) % tick[i]:
                raise ValueError("bad config")
            self.c.append(self.c[-1] + (end - lo[i]) // tick[i])
        self.top = self.c.pop()                        # 多出来的最后一个数：最高价的序号

    def idx(self, p):                                  # 合法价格 -> 序号
        if not self.lo[0] <= p <= self.hi:
            raise ValueError("price out of range")
        s = bisect_right(self.lo, p) - 1               # 最后一个下限不超过 p 的区间
        q, r = divmod(p - self.lo[s], self.tick[s])
        if r:
            raise ValueError("not on the price grid")
        return self.c[s] + q

    def price(self, k):                                # 序号 -> 价格
        if not 0 <= k <= self.top:
            raise ValueError("off the ladder")
        s = bisect_right(self.c, k) - 1
        return self.lo[s] + (k - self.c[s]) * self.tick[s]

    def move(self, p, n):
        return self.price(self.idx(p) + n)

    def count(self, p, q):                             # 含两端
        return abs(self.idx(p) - self.idx(q)) + 1


if __name__ == "__main__":
    L = Ladder([995, 1000], [1, 2], 1006)              # 单位 0.01 元：10 元以下每格 1，以上每格 2
    print("move(998, +3) =", L.move(998, 3))
    print("count(998, 1004) =", L.count(998, 1004))
    print("move(1004, -4) =", L.move(1004, -4))
