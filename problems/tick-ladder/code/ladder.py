"""第 32 题：可配置的价格阶梯（不同价格区间的最小变动价位不同）。

两个操作：
    move(price, n)：从一个合法价格出发，走 n 个价位（n 可以为负），返回到达的价格。
    count(p, q)：两个合法价格之间（含两端）一共有几个合法价位。
两者都要能跨越区间边界。

做法：给每个合法价格编一个整数序号（第几个价位）。序号和价格一一对应、单调递增，
那么 move = 序号加 n 再换回价格，count = 序号之差的绝对值 + 1。
价格一律换成"最小单位"的整数（比如 0.001 元为 1），避免浮点误差。
"""
from bisect import bisect_right
from decimal import Decimal


class LadderError(ValueError):
    pass


class Ladder:
    def __init__(self, table, max_price):
        """table：[(区间下限, 这个区间的最小变动价位), ...]，按下限从小到大；最后一个区间一直到 max_price。
        数字用字符串给（"0.25"），避免 0.1 这种浮点数一进来就不精确。"""
        nums = [str(x) for pair in table for x in pair] + [str(max_price)]
        self.decimals = max(max(-Decimal(x).as_tuple().exponent, 0) for x in nums)   # 最多几位小数
        self.scale = 10 ** self.decimals                                              # 价格 × scale = 整数
        self.lo = [self.to_units(a) for a, _ in table]
        self.tick = [self.to_units(t) for _, t in table]
        self.max = self.to_units(max_price)
        self._validate()
        # idx[i] = 区间 i 的下限是第几个价位（从最低价位 0 开始数）
        self.idx = [0]
        for i in range(len(self.lo) - 1):
            self.idx.append(self.idx[-1] + (self.lo[i + 1] - self.lo[i]) // self.tick[i])
        self.max_index = self.idx[-1] + (self.max - self.lo[-1]) // self.tick[-1]

    def _validate(self):
        """配置本身要合法：下限严格递增、价位为正、每个区间的长度是它价位的整数倍（否则边界价格走不到）。"""
        if any(t <= 0 for t in self.tick):
            raise LadderError("tick must be positive")
        bounds = self.lo + [self.max]
        for i in range(len(self.lo)):
            if bounds[i + 1] <= bounds[i]:
                raise LadderError("boundaries must be strictly increasing")
            if (bounds[i + 1] - bounds[i]) % self.tick[i] != 0:
                raise LadderError(f"segment starting at {self.fmt(bounds[i])} is not a multiple of its tick")

    # ---------- 价格和整数单位的互相转换 ----------
    def to_units(self, price):
        q = Decimal(str(price)) * self.scale
        if q != q.to_integral_value():
            raise LadderError(f"{price} has more decimals than the ladder allows")
        return int(q)

    def fmt(self, units):
        return f"{Decimal(units) / self.scale:.{self.decimals}f}"

    # ---------- 核心：价格 ↔ 序号 ----------
    def _seg_of_price(self, u):
        """价格落在哪个区间：最后一个下限 ≤ u 的区间（边界价格算上面那个区间，它在两个网格上都合法）。"""
        return bisect_right(self.lo, u) - 1

    def is_valid(self, price):
        u = self.to_units(price) if not isinstance(price, int) else price
        if u < self.lo[0] or u > self.max:
            return False
        s = self._seg_of_price(u)
        return (u - self.lo[s]) % self.tick[s] == 0

    def index(self, price):
        """合法价格 → 序号。"""
        u = self.to_units(price) if not isinstance(price, int) else price
        if not self.is_valid(u):
            raise LadderError(f"{self.fmt(u)} is not a valid price")
        s = self._seg_of_price(u)
        return self.idx[s] + (u - self.lo[s]) // self.tick[s]

    def price_at(self, i):
        """序号 → 价格（整数单位）。"""
        if i < 0 or i > self.max_index:
            raise LadderError("out of the ladder")
        s = bisect_right(self.idx, i) - 1      # 最后一个"下限序号 ≤ i"的区间
        return self.lo[s] + (i - self.idx[s]) * self.tick[s]

    # ---------- 题目要的两个操作 ----------
    def move(self, price, n):
        """从合法价格走 n 个价位（n 为负就往下走），返回价格字符串。超出阶梯两端报错。"""
        return self.fmt(self.price_at(self.index(price) + n))

    def count(self, p, q):
        """p 和 q 之间（含两端）的合法价位个数。"""
        return abs(self.index(q) - self.index(p)) + 1

    # ---------- 实用的附加操作 ----------
    def tick_up(self, price):
        """往上走一格的价位大小（在边界上，往上和往下的价位可能不同）。"""
        u = self.to_units(price)
        return self.fmt(self.price_at(self.index(u) + 1) - u)

    def tick_down(self, price):
        u = self.to_units(price)
        return self.fmt(u - self.price_at(self.index(u) - 1))

    def round_price(self, price, direction):
        """把任意价格取整到合法价位：direction="down" 取不超过它的最大合法价（买单用），"up" 取不低于它的最小合法价（卖单用）。"""
        u = self.to_units(price)
        u = min(max(u, self.lo[0]), self.max)
        s = self._seg_of_price(u)
        k, r = divmod(u - self.lo[s], self.tick[s])
        down = self.lo[s] + k * self.tick[s]
        if direction == "down" or r == 0:
            return self.fmt(down)
        return self.fmt(min(down + self.tick[s], self.max))

    def all_prices(self):
        """把所有合法价格列出来（只用于测试、画图）。"""
        return [self.price_at(i) for i in range(self.max_index + 1)]


# 港交所证券的传统价位表（2025 年 8 月第一阶段调整之前的版本），只作为例子
HKEX_TABLE = [("0.01", "0.001"), ("0.25", "0.005"), ("0.50", "0.010"), ("10.00", "0.020"), ("20.00", "0.050"),
              ("100.00", "0.100"), ("200.00", "0.200"), ("500.00", "0.500"), ("1000.00", "1.000"),
              ("2000.00", "2.000"), ("5000.00", "5.000")]
HKEX_MAX = "9995.00"


def naive_move(price, n, table):
    """错误示范：用浮点数，并且一直用起点所在区间的价位走 n 步（不管中途是否跨过边界）。"""
    p = float(price)
    lo = [float(a) for a, _ in table]
    tick = float(table[bisect_right(lo, p) - 1][1])
    return p + n * tick
