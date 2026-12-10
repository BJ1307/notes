"""第 53 题：generator 和 list 的区别。

讲义里的表格都来自这里：
  trace_pipeline   读 → 过滤 → 平方 → 只要前 2 个：list 版和 generator 版各做了哪些事、按什么顺序
  state_trace      一个生成器函数从创建到结束，每一步的状态、局部变量、产出的值
  exhaustion       生成器只能遍历一次
  memory           list 和 generator 本身的大小；求和过程中的内存峰值（tracemalloc）
  timing           求和的耗时：list 推导式 vs 生成器表达式
  short_circuit    any(...) 遇到第一个 True 就停：生成器少算多少次
  stream_ticks     逐行读一个成交记录文件、边读边算 VWAP：内存不随文件变大
  fib / running_mean / flatten   无限序列、send、yield from
"""
import inspect
import itertools
import os
import sys
import tempfile
import timeit
import tracemalloc


# ---------- 1. 同一条流水线：一次全算完 vs 用到才算 ----------

def trace_pipeline(data, lazy, take=2):
    """读 → 只留偶数 → 平方 → 取前 take 个。返回 (结果, 事件列表)。事件按发生顺序记录。"""
    log = []

    def read(xs):
        for x in xs:
            log.append(f"读 {x}")
            yield x

    def keep_even(xs):
        for x in xs:
            ok = x % 2 == 0
            log.append(f"查 {x}{'✓' if ok else '✗'}")
            if ok:
                yield x

    def square(xs):
        for x in xs:
            log.append(f"平方 {x}→{x * x}")
            yield x * x

    if lazy:                                         # 生成器版：每一层都是"要一个才算一个"
        stream = square(keep_even(read(data)))
        out = []
        for y in itertools.islice(stream, take):     # 只向最外层要 take 个
            log.append(f"取 {y}")
            out.append(y)
    else:                                            # list 版：每一层都先把整批算完，再交给下一层
        a = list(read(data))
        b = list(keep_even(a))
        c = list(square(b))
        out = c[:take]
        for y in out:
            log.append(f"取 {y}")
    return out, log


# ---------- 2. 生成器函数一步一步的状态 ----------

def countdown(n):
    """一个最简单的生成器函数：从 n 数到 1。"""
    while n > 0:
        yield n          # 交出 n，暂停在这里；下次 next() 从这一行之后继续
        n -= 1
    return "done"        # 生成器里的 return 变成 StopIteration("done")


def state_trace(n=3):
    """记录 countdown(n) 每次 next() 前后的状态、局部变量 n、拿到的值。"""
    g = countdown(n)
    rows = [("g = countdown(3)", inspect.getgeneratorstate(g), dict(inspect.getgeneratorlocals(g)), "（函数体还一行都没执行）")]
    while True:
        try:
            v = next(g)
            rows.append(("next(g)", inspect.getgeneratorstate(g), dict(inspect.getgeneratorlocals(g)), f"得到 {v}"))
        except StopIteration as e:
            rows.append(("next(g)", inspect.getgeneratorstate(g), dict(inspect.getgeneratorlocals(g)),
                         f"StopIteration，返回值 {e.value!r}"))
            break
    return rows


# ---------- 3. 只能遍历一次 ----------

def exhaustion():
    g = (x * x for x in range(4))
    first = list(g)
    second = list(g)
    lst = [x * x for x in range(4)]
    return first, second, list(lst), list(lst)


def check_twice_bug(prices):
    """常见的错：先 max 再 min，对生成器第二次遍历时已经空了。"""
    try:
        return max(prices), min(prices)
    except ValueError as e:                          # min() arg is an empty sequence
        return f"ValueError: {e}"


# ---------- 4. 内存 ----------

def peak_bytes(fn):
    """运行 fn()，返回期间 Python 分配内存的峰值（字节）。"""
    tracemalloc.start()
    tracemalloc.reset_peak()
    fn()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak


def memory(ns):
    """每个 n：list 推导式的 getsizeof、生成器表达式的 getsizeof、两种求和的内存峰值。"""
    out = []
    for n in ns:
        lst_size = sys.getsizeof([x * x for x in range(n)])
        gen_size = sys.getsizeof(x * x for x in range(n))
        pk_list = peak_bytes(lambda: sum([x * x for x in range(n)]))
        pk_gen = peak_bytes(lambda: sum(x * x for x in range(n)))
        out.append((n, lst_size, gen_size, pk_list, pk_gen))
    return out


# ---------- 5. 时间 ----------

def timing(ns, repeat=3):
    """sum 的耗时（秒）：list 推导式、生成器表达式、内置 range 求和公式之外的 map 写法。"""
    out = []
    for n in ns:
        num = max(1, 2_000_000 // n)
        env = {"n": n}
        t_list = min(timeit.repeat("sum([x * x for x in range(n)])", globals=env, number=num, repeat=repeat)) / num
        t_gen = min(timeit.repeat("sum(x * x for x in range(n))", globals=env, number=num, repeat=repeat)) / num
        t_map = min(timeit.repeat("sum(map(lambda x: x * x, range(n)))", globals=env, number=num, repeat=repeat)) / num
        out.append((n, t_list, t_gen, t_map))
    return out


def reuse_timing(n=100_000, uses=3):
    """要遍历 uses 次时：建一次 list 反复用 vs 每次重新生成。"""
    env = {"n": n, "uses": uses}
    t_list = min(timeit.repeat("l = [x * x for x in range(n)]\nfor _ in range(uses): sum(l)", globals=env, number=5, repeat=3)) / 5
    t_gen = min(timeit.repeat("for _ in range(uses): sum(x * x for x in range(n))", globals=env, number=5, repeat=3)) / 5
    return t_list, t_gen


# ---------- 6. 短路 ----------

def short_circuit(data, threshold):
    """any(x > threshold)：生成器版和 list 版各调用了几次判断函数。"""
    calls = {"gen": 0, "list": 0}

    def big(x, key):
        calls[key] += 1
        return x > threshold

    r1 = any(big(x, "gen") for x in data)
    r2 = any([big(x, "list") for x in data])
    return r1, r2, calls["gen"], calls["list"]


# ---------- 7. 流式处理一个大文件 ----------

def write_ticks(path, n):
    """写一个假的成交记录文件：每行 "价格,数量"。价格和数量由一个简单的整数公式确定，可复现。"""
    with open(path, "w") as f:
        for i in range(n):
            price = 100 + ((i * 7919) % 1000) / 100      # 100.00 ~ 109.99
            qty = 1 + (i * 104729) % 50
            f.write(f"{price:.2f},{qty}\n")


def vwap_readlines(path):
    """一次读进所有行（list），再算 VWAP。"""
    with open(path) as f:
        lines = f.readlines()
    pv = q = 0.0
    for ln in lines:
        p, v = ln.split(",")
        pv += float(p) * int(v); q += int(v)
    return pv / q


def parse(lines):
    """生成器：把每一行解析成 (价格, 数量)。"""
    for ln in lines:
        p, v = ln.split(",")
        yield float(p), int(v)


def vwap_stream(path):
    """文件对象本身就是一个"逐行产出"的迭代器：边读边算，任何时刻只拿着一行。"""
    with open(path) as f:
        pv = q = 0.0
        for p, v in parse(f):
            pv += p * v; q += v
    return pv / q


def stream_ticks(ns):
    """不同行数的文件：两种写法的结果和内存峰值。"""
    out = []
    d = tempfile.mkdtemp()
    for n in ns:
        path = os.path.join(d, f"ticks_{n}.csv")
        write_ticks(path, n)
        r1, r2 = vwap_readlines(path), vwap_stream(path)
        out.append((n, os.path.getsize(path), r1, r2, peak_bytes(lambda: vwap_readlines(path)), peak_bytes(lambda: vwap_stream(path))))
    return out


# ---------- 8. 无限序列、send、yield from ----------

def fib():
    """无限的斐波那契数列：永远不会结束，只能用 islice、break 之类取一部分。"""
    a, b = 0, 1
    while True:
        yield a
        a, b = b, a + b


def running_mean():
    """协程：每次用 send(x) 送进一个数，返回到目前为止的平均值。"""
    total, count, mean = 0.0, 0, None
    while True:
        x = yield mean          # 把当前平均值交出去，同时接收 send 进来的新数
        total += x
        count += 1
        mean = total / count


def send_demo(xs):
    g = running_mean()
    next(g)                     # "预激"：先跑到第一个 yield，才能 send
    return [(x, g.send(x)) for x in xs]


def flatten(nested):
    """yield from：把子生成器产出的东西原样转交出去，用来递归地展开嵌套 list。"""
    for item in nested:
        if isinstance(item, list):
            yield from flatten(item)
        else:
            yield item


def range_facts(n=10**9):
    """range 不是生成器：有长度、能下标、能反复遍历、in 是 O(1)，大小固定。"""
    r = range(n)
    g = (x for x in range(n))
    return dict(len_r=len(r), r_idx=r[123_456_789], contains=(999_999_999 in r), size_r=sys.getsizeof(r),
                size_g=sys.getsizeof(g), has_len_g=hasattr(g, "__len__"))


if __name__ == "__main__":
    print(trace_pipeline(range(1, 9), lazy=False))
    print(trace_pipeline(range(1, 9), lazy=True))
    for r in state_trace():
        print(r)
    print(exhaustion())
    print(short_circuit(range(1, 1_000_001), 10))
    print(list(itertools.islice(fib(), 12)))
    print(send_demo([10, 20, 60]))
    print(list(flatten([1, [2, [3, 4]], 5])))
    print(range_facts())
