"""第 83 题：给一个 Order 结构，设计 OOP 接口，实现事件过滤：
"看到 5 个成交价 ≥ 100 的订单之后，输出接下来 3 个买单"。

设计（和 C++ 版一一对应）：
  Predicate   无状态的条件：test(order) -> bool。PriceAtLeast、SideIs、AllOf、AnyOf、Not
  Stage       有状态的阶段：on_order(order) -> 是否输出；done()；reset()
              WaitFor(条件, n)    只计数、不输出，看到 n 个满足条件的订单后完成
              TakeNext(条件, k)   输出接下来 k 个满足条件的订单，然后完成
              Sequence([...])     按顺序跑几个阶段；完成某阶段的那个订单不会再交给下一阶段；repeat=True 时循环
              PerSymbol(工厂)     每个代码一份独立的阶段（每个订单只查一次字典）
  OrderSource 订单从哪来：StreamSource（生产：逐行解析文本流）、ListSource（测试：内存里的列表）
  OrderSink   输出到哪去：PrintSink（生产）、RecordingSink（测试：记下来方便断言）
  run(source, stage, sink)  引擎：把订单一个个交给阶段，需要输出的交给 sink
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Order:
    id: int
    symbol: str
    side: str          # "B" 买 / "S" 卖
    price: float       # 成交价
    qty: int
    ts: int


# ---------- 条件 ----------
class Predicate(ABC):
    @abstractmethod
    def test(self, o: Order) -> bool: ...


class PriceAtLeast(Predicate):
    def __init__(self, px):
        self.px = px

    def test(self, o):
        return o.price >= self.px


class SideIs(Predicate):
    def __init__(self, side):
        self.side = side

    def test(self, o):
        return o.side == self.side


class AllOf(Predicate):
    def __init__(self, *ps):
        self.ps = ps

    def test(self, o):
        return all(p.test(o) for p in self.ps)


class AnyOf(Predicate):
    def __init__(self, *ps):
        self.ps = ps

    def test(self, o):
        return any(p.test(o) for p in self.ps)


class Not(Predicate):
    def __init__(self, p):
        self.p = p

    def test(self, o):
        return not self.p.test(o)


# ---------- 阶段 ----------
class Stage(ABC):
    @abstractmethod
    def on_order(self, o: Order) -> bool: ...

    @abstractmethod
    def done(self) -> bool: ...

    @abstractmethod
    def reset(self) -> None: ...


class WaitFor(Stage):
    def __init__(self, pred, n):
        self.pred, self.n, self.count = pred, n, 0

    def on_order(self, o):
        if self.count < self.n and self.pred.test(o):
            self.count += 1
        return False                                   # 只计数，从不输出

    def done(self):
        return self.count >= self.n

    def reset(self):
        self.count = 0


class WaitForWithin(Stage):
    """拓展："window 时间之内看到 n 个满足条件的订单"。只存满足条件的时间戳，过期的从左边弹出。"""
    def __init__(self, pred, n, window):
        from collections import deque
        self.pred, self.n, self.window, self.ts = pred, n, window, deque()

    def on_order(self, o):
        if len(self.ts) < self.n and self.pred.test(o):
            self.ts.append(o.ts)
            while o.ts - self.ts[0] > self.window:     # 比当前早超过 window 的不算
                self.ts.popleft()
        return False

    def done(self):
        return len(self.ts) >= self.n

    def reset(self):
        self.ts.clear()


class TakeNext(Stage):
    def __init__(self, pred, k):
        self.pred, self.k, self.taken = pred, k, 0

    def on_order(self, o):
        if self.taken < self.k and self.pred.test(o):
            self.taken += 1
            return True
        return False

    def done(self):
        return self.taken >= self.k

    def reset(self):
        self.taken = 0


class Sequence(Stage):
    def __init__(self, stages, repeat=False):
        self.stages, self.repeat, self.cur = list(stages), repeat, 0

    def on_order(self, o):
        if self.cur == len(self.stages):               # 一次性的规则已经跑完
            return False
        out = self.stages[self.cur].on_order(o)
        if self.stages[self.cur].done():
            self.cur += 1                              # 完成当前阶段的订单不再交给下一个阶段
            if self.cur == len(self.stages) and self.repeat:
                self.reset()                           # 循环：下一个订单从第一个阶段重新开始
        return out

    def done(self):
        return not self.repeat and self.cur == len(self.stages)

    def reset(self):
        self.cur = 0
        for s in self.stages:
            s.reset()


class PerSymbol(Stage):
    """每个代码一份独立的阶段。工厂函数负责造一份新的阶段。"""

    def __init__(self, factory):
        self.factory, self.by_symbol = factory, {}

    def on_order(self, o):
        st = self.by_symbol.get(o.symbol)              # 只查一次
        if st is None:
            st = self.by_symbol[o.symbol] = self.factory()
        return st.on_order(o)

    def done(self):
        return False

    def reset(self):
        self.by_symbol.clear()


# ---------- 输入、输出 ----------
class OrderSource(ABC):
    @abstractmethod
    def __iter__(self): ...


class ListSource(OrderSource):                         # 测试用：订单就在内存里
    def __init__(self, orders):
        self.orders = orders

    def __iter__(self):
        return iter(self.orders)


class StreamSource(OrderSource):                       # 生产用：逐行解析 "id,symbol,side,price,qty,ts"
    def __init__(self, lines):
        self.lines = lines

    def __iter__(self):
        for line in self.lines:
            line = line.strip()
            if not line:
                continue
            i, sym, side, px, qty, ts = line.split(",")
            yield Order(int(i), sym, side, float(px), int(qty), int(ts))


class OrderSink(ABC):
    @abstractmethod
    def emit(self, o: Order) -> None: ...


class RecordingSink(OrderSink):                        # 测试用：记下来
    def __init__(self):
        self.out = []

    def emit(self, o):
        self.out.append(o)


class PrintSink(OrderSink):                            # 生产用：这里打印，真实系统里是发消息 / 下单
    def emit(self, o):
        print(f"EMIT {o.id} {o.symbol} {o.side} {o.price:.2f} {o.qty}")


def run(source, stage, sink):
    n = 0
    for o in source:
        if stage.on_order(o):
            sink.emit(o)
            n += 1
    return n


def the_rule(repeat=False, px=100.0, n=5, k=3):
    """题目的规则：看到 n 个价格 ≥ px 的订单之后，输出接下来 k 个买单。"""
    return Sequence([WaitFor(PriceAtLeast(px), n), TakeNext(SideIs("B"), k)], repeat=repeat)


def reference(orders, px=100.0, n=5, k=3, repeat=False):
    """不用任何类、直接按题意写的版本，用来对拍。"""
    out, count, taken, phase = [], 0, 0, 0
    for o in orders:
        if phase == 0:
            if o.price >= px:
                count += 1
                if count == n:
                    phase, taken = 1, 0
        elif phase == 1:
            if o.side == "B":
                out.append(o.id)
                taken += 1
                if taken == k:
                    if repeat:
                        phase, count = 0, 0
                    else:
                        phase = 2
    return out



def reference_window(orders, px=100.0, n=5, window=50, k=3):
    """拓展的参照实现：对每个满足条件的订单，直接数它之前 window 时间内（含它自己）满足条件的订单数。"""
    hits, out, phase, taken = [], [], 0, 0
    for o in orders:
        if phase == 0:
            if o.price >= px:
                hits.append(o.ts)
                if sum(1 for t in hits if o.ts - t <= window) >= n:
                    phase = 1
        elif phase == 1 and o.side == "B" and taken < k:
            out.append(o.id)
            taken += 1
    return out

# ---------- 随机订单流（和 C++ 用同样的文本） ----------
GOLDEN = np.uint64(0x9E3779B97F4A7C15)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)
SYMBOLS = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOG", "TSLA", "AMD"]


def uniforms01(seed, n):
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) * 2.0 ** -53


def random_orders(n, seed, n_symbols=3):
    u = uniforms01(seed, 4 * n)
    out = []
    for i in range(n):
        px = 96.0 + round(u[4 * i] * 800) / 100          # 96.00 .. 104.00
        out.append(Order(i + 1, SYMBOLS[int(u[4 * i + 1] * n_symbols)], "B" if u[4 * i + 2] < 0.5 else "S", px,
                         100 * (1 + int(u[4 * i + 3] * 5)), 1000 + 10 * i))
    return out


def to_lines(orders):
    return [f"{o.id},{o.symbol},{o.side},{o.price:.2f},{o.qty},{o.ts}" for o in orders]


if __name__ == "__main__":
    orders = random_orders(30, 1, 1)
    for o in orders[:12]:
        print(o)
    sink = RecordingSink()
    run(ListSource(orders), the_rule(), sink)
    print("输出:", [o.id for o in sink.out], " 参照:", reference(orders))
    sink2 = RecordingSink()
    run(StreamSource(to_lines(orders)), the_rule(repeat=True), sink2)
    print("循环:", [o.id for o in sink2.out], " 参照:", reference(orders, repeat=True))
    big = random_orders(2000, 2, 3)
    s3 = RecordingSink()
    run(ListSource(big), PerSymbol(lambda: the_rule(repeat=True)), s3)
    ref = sorted(sum((reference([o for o in big if o.symbol == s], repeat=True) for s in SYMBOLS[:3]), []))
    print("每个代码:", len(s3.out), sorted(o.id for o in s3.out) == ref)
