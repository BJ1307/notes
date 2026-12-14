"""考场版（Python）：看到 n 个价格不低于 th 的订单之后，输出接下来 k 个买单。
输入输出和 eventfilter_exam.cpp 相同。"""
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class Order:
    id: int
    sym: str
    side: str
    px: float
    qty: int


class Filter(ABC):                                   # 规则的接口
    @abstractmethod
    def on_order(self, o) -> bool: ...


class CountThenTake(Filter):
    def __init__(self, th, n, k, repeat=False):
        self.th, self.n, self.k, self.repeat = th, n, k, repeat
        self.seen = self.taken = 0

    def on_order(self, o):
        if self.seen < self.n:                       # 第一阶段：数
            if o.px >= self.th:
                self.seen += 1
            return False                             # 触发者自己不输出
        if self.taken < self.k and o.side == "B":    # 第二阶段：取买单
            self.taken += 1
            if self.taken == self.k and self.repeat:
                self.seen = self.taken = 0
            return True
        return False


class Sink(ABC):                                     # 输出的接口
    @abstractmethod
    def emit(self, o) -> None: ...


class PrintSink(Sink):                               # 生产：发出去（这里打印）
    def emit(self, o):
        print(o.id)


class TestSink(Sink):                                # 测试：记下来
    def __init__(self):
        self.ids = []

    def emit(self, o):
        self.ids.append(o.id)


def process(orders, f, s):                           # 引擎：只认基类
    for o in orders:
        if f.on_order(o):
            s.emit(o)


def main():
    tok = sys.stdin.read().split()
    th, n, k, rep = float(tok[0]), int(tok[1]), int(tok[2]), int(tok[3])
    orders = [Order(int(tok[i]), tok[i + 1], tok[i + 2], float(tok[i + 3]), int(tok[i + 4])) for i in range(4, len(tok), 5)]
    process(orders, CountThenTake(th, n, k, rep != 0), PrintSink())


if __name__ == "__main__":
    main()
