"""第 87 题：Python 函数的默认参数为什么不推荐用空列表。

关键事实：默认值在 def 语句执行的那一刻求值一次，存进函数对象的 __defaults__；之后每次调用省略这个参数，
用的都是同一个对象。默认值是可变对象（list、dict、set）时，在函数里修改它，修改会一直留到下一次调用。

  add_order_bad      默认参数是 []：订单在不同的调用之间越积越多
  add_order_good     默认参数是 None，进函数再建新列表：每次调用互不影响
  trace_calls(f, n)  连续调用 n 次，记下每次的返回值、列表的 id、调用后的 __defaults__
  log_bad / log_good 默认参数是 time.time()：时间戳在 import 那一刻就被定死了
  Strategy           类属性是可变对象：所有实例共享同一个列表（同一个坑的另一种形式）
"""
import time


def add_order_bad(order, book=[]):          # 默认值 [] 只在 def 执行时创建一次
    book.append(order)                      # 修改的是那唯一的一个列表
    return book


def add_order_good(order, book=None):       # 用 None 当"没有传"的标记
    if book is None:                        # 没传：现在才新建一个列表
        book = []
    book.append(order)
    return book


def trace_calls(f, n):
    """连续调用 f("o1")、f("o2")……，每次记下：返回的列表（复制一份）、它的 id、调用后函数的默认值。"""
    rows = []
    for k in range(1, n + 1):
        out = f(f"o{k}")
        rows.append((k, list(out), id(out), repr(f.__defaults__)))
    return rows


def log_bad(msg, ts=time.time()):           # time.time() 在 def 执行（import）时只算一次
    return (ts, msg)


def log_good(msg, ts=None):
    if ts is None:
        ts = time.time()                    # 每次调用时才取当前时间
    return (ts, msg)


class Strategy:
    orders = []                             # 类属性：所有实例共用这一个列表

    def __init__(self, name):
        self.name = name

    def send(self, order):
        self.orders.append((self.name, order))   # self.orders 找不到实例属性，就找到类属性


class StrategyFixed:
    def __init__(self, name):
        self.name = name
        self.orders = []                    # 实例属性：每个实例自己的列表

    def send(self, order):
        self.orders.append((self.name, order))


def memo_fib(n, cache={0: 0, 1: 1}):        # 少数"故意利用"它的写法：跨调用的缓存
    if n not in cache:
        cache[n] = memo_fib(n - 1) + memo_fib(n - 2)
    return cache[n]



def add_iadd(order, book=[]):                # += 对列表是原地扩展：改的是默认的那个列表
    book += [order]
    return book


def add_concat(order, book=[]):              # book + [...] 先造一个新列表，再让名字 book 指向它
    book = book + [order]
    return book


def late_binding():
    """拓展：闭包里的变量在调用时才去找（晚绑定）；默认参数在创建时就算好（早绑定）。"""
    late = [lambda: i for i in range(3)]             # 三个函数都引用同一个名字 i，调用时 i 已经是 2
    early = [lambda i=i: i for i in range(3)]        # i=i：创建每个 lambda 时把当时的 i 存进默认值
    return [f() for f in late], [f() for f in early]

if __name__ == "__main__":
    for row in trace_calls(add_order_bad, 3):
        print("坏：", row)
    for row in trace_calls(add_order_good, 3):
        print("好：", row)
    a = log_bad("A"); time.sleep(0.01); b = log_bad("B")
    print("默认时间戳一样吗：", a[0] == b[0])
    s1, s2 = Strategy("mm"), Strategy("arb")
    s1.send("buy 100")
    print("另一个策略看到的订单：", s2.orders)
    print(memo_fib(80), len(memo_fib.__defaults__[0]))
