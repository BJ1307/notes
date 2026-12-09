"""Python 的"默认值只在定义函数时求值一次"：坑、修法、它有用的地方，以及同一根源的闭包晚绑定。"""
import time
from dataclasses import dataclass, field


def append_bad(x, lst=[]):            # 默认的列表在 def 执行时就建好了，所有调用共用这一个
    lst.append(x)
    return lst


def append_good(x, lst=None):         # 惯用修法：用 None 当"没传"的标记，每次调用在函数里新建
    if lst is None:
        lst = []
    lst.append(x)
    return lst


def stamp(t=time.time()):             # 同样的原因：时间只在定义时取了一次
    return t


def fib(n, _cache={0: 0, 1: 1}):      # 故意利用它：跨调用共享的缓存（更推荐 functools.lru_cache）
    if n not in _cache:
        _cache[n] = fib(n - 1) + fib(n - 2)
    return _cache[n]


def closures_late():                  # 闭包记住的是变量 i 本身，不是当时的值；调用时 i 已经是 2
    return [lambda: i for i in range(3)]


def closures_fixed():                 # 修法反而用了"默认值在定义时求值"：把当时的 i 存进默认值
    return [lambda i=i: i for i in range(3)]


@dataclass
class Portfolio:                      # dataclass 直接禁止可变默认值，要求用 default_factory
    positions: list = field(default_factory=list)


def dataclass_rejects_mutable_default():
    try:
        @dataclass
        class Bad:
            positions: list = []
    except ValueError as e:
        return str(e)
    return "no error"


if __name__ == "__main__":
    print("append_bad:", append_bad(1), append_bad(2))
    print("append_bad.__defaults__:", append_bad.__defaults__)
    print("append_good:", append_good(1), append_good(2))
    a = stamp(); time.sleep(0.01); b = stamp()
    print("stamp() 两次相同：", a == b)
    print("fib(80) =", fib(80), " 缓存里有", len(fib.__defaults__[0]), "项")
    print("闭包晚绑定：", [f() for f in closures_late()], " 修好以后：", [f() for f in closures_fixed()])
    p, q = Portfolio(), Portfolio(); p.positions.append("ES")
    print("dataclass + default_factory：", p.positions, q.positions)
    print("dataclass 写 = []：", dataclass_rejects_mutable_default())
