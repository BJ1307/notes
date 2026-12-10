"""第 63 题：C++ 和 Python 的区别——用测量说话。

同一个算法在 Python 和 C++ 里各跑一遍，比较：
  sum_loop        最简单的循环：0 + 1 + … + (n−1)
  path_pnl        依赖路径的循环（无法用 numpy 向量化）：指数均线 + 突破入场 + 回撤止损
  memory_sizes    100 万个数放在 list 里和放在 numpy 数组里各占多少内存
  call_overhead   调用一个什么都不做的函数要多久
  latency_jitter  每次迭代都新建小对象时，单次耗时的分位数（看尾部：垃圾回收造成的停顿）
  gil_threads     纯 Python 的计算放进多个线程，会不会变快（GIL）
随机数用 splitmix64 + Box–Muller，和 C++ 版本逐位相同，所以两边算出的盈亏完全一样，只比速度。
"""
import gc
import sys
import threading
import time
import tracemalloc
from collections import deque

import numpy as np

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)
TWO53 = 2.0 ** -53


def splitmix64(seed, n):
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        return z ^ (z >> np.uint64(31))


def normals(seed, n):
    o = splitmix64(seed, 2 * n)
    u1 = ((o[0::2] >> np.uint64(11)).astype(np.float64) + 1.0) * TWO53
    u2 = (o[1::2] >> np.uint64(11)).astype(np.float64) * TWO53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def prices(n, seed):
    """一条随机游走的价格：100 + 累计和(正态数)。"""
    return 100.0 + np.cumsum(normals(seed, n))


def timeit(f, *args, repeat=3):
    """跑 repeat 次取最快的一次（排除偶然的干扰），返回 (秒, 结果)。"""
    best, out = float("inf"), None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = f(*args)
        best = min(best, time.perf_counter() - t0)
    return best, out


def sum_loop(n):
    """纯 Python 的 for 循环：每一步都要取对象、查类型、调用加法、分配新的整数对象。"""
    s = 0
    for i in range(n):
        s += i
    return s


def sum_numpy(n):
    """numpy：循环在 C 里做，数据是连续的 64 位整数。"""
    return int(np.arange(n, dtype=np.int64).sum())


def path_pnl(x, alpha=0.02, k=3.0):
    """依赖路径的策略：均线 m 跟着价格走；价格高出均线 k 就买 1 手，从入场价回撤 k 就卖。
    每一步的决定依赖上一步的状态（有没有仓位、入场价），所以没法写成整列的 numpy 运算。"""
    m = x[0]
    pos, entry, pnl, trades = 0, 0.0, 0.0, 0
    for i in range(1, len(x)):
        p = x[i]
        m += alpha * (p - m)
        if pos == 0 and p > m + k:
            pos, entry, trades = 1, p, trades + 1
        elif pos == 1 and p < entry - k:
            pnl += p - entry
            pos = 0
        elif pos == 1 and p > entry:
            entry = p                      # 回撤止损：入场价跟着新高上移
    return pnl, trades


def memory_sizes(n=1_000_000):
    """用 tracemalloc 量真实分配：Python list 里每个元素是一个独立的浮点对象（24 字节）+ list 里的一个指针（8 字节）。"""
    tracemalloc.start()
    a = [float(i) for i in range(n)]
    lst = tracemalloc.get_traced_memory()[0]
    del a
    tracemalloc.stop()
    tracemalloc.start()
    b = np.arange(n, dtype=np.float64)
    arr = tracemalloc.get_traced_memory()[0]
    del b
    tracemalloc.stop()
    return lst, arr, n * 8


def nothing(x):
    return x


def call_overhead(n=2_000_000):
    """n 次调用空函数的时间减去 n 次直接赋值的时间，再除以 n：每次调用的额外开销（纳秒）。"""
    def with_call():
        y = 0
        for i in range(n):
            y = nothing(i)
        return y

    def inline():
        y = 0
        for i in range(n):
            y = i
        return y

    t_call, _ = timeit(with_call)
    t_inline, _ = timeit(inline)
    return (t_call - t_inline) / n * 1e9


def latency_jitter(n=400_000, keep_n=300_000, disable_gc=False):
    """模拟处理行情：每来一条消息新建一个小字典（像一个订单对象），保留最近 keep_n 个（像一个很大的订单簿）。
    记录每次处理用了多少纳秒，返回 (p50, p99, p99.9, 最大, 超过 50 微秒的次数)。
    活着的容器对象很多时，Python 的分代垃圾回收偶尔要把它们全部扫一遍，那一次就会停很久。"""
    if disable_gc:
        gc.disable()
    keep = deque()
    lat = np.empty(n)
    clock = time.perf_counter_ns
    for i in range(n):
        t0 = clock()
        o = {"id": i, "px": 100.0 + (i % 7), "qty": i % 5, "side": i & 1, "refs": [i]}
        keep.append(o)
        if len(keep) > keep_n:
            keep.popleft()
        lat[i] = clock() - t0
    if disable_gc:
        gc.enable()
    p50, p99, p999 = np.percentile(lat, [50, 99, 99.9])
    return float(p50), float(p99), float(p999), float(lat.max()), int(np.sum(lat > 50_000))


def busy(n):
    s = 0
    for i in range(n):
        s += i * i % 7
    return s


def gil_threads(nthreads, work=3_000_000):
    """把同样多的纯 Python 计算平分给 nthreads 个线程，返回总耗时。有 GIL 时线程数越多也不会更快。"""
    per = work // nthreads
    ts = [threading.Thread(target=busy, args=(per,)) for _ in range(nthreads)]
    t0 = time.perf_counter()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return time.perf_counter() - t0


def load_fastpath(src, outdir):
    """把 fastpath.cpp 编译成共享库，用 ctypes 加载，返回一个和 path_pnl 用法一样的 Python 函数。"""
    import ctypes
    import subprocess
    from pathlib import Path
    so = Path(outdir) / "libfastpath.so"
    subprocess.run(["g++", "-std=c++17", "-O2", "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    dp = ctypes.POINTER(ctypes.c_double)
    lib.path_pnl.argtypes = [dp, ctypes.c_size_t, ctypes.c_double, ctypes.c_double, dp]   # 告诉 ctypes 参数类型
    lib.path_pnl.restype = None

    def f(x, alpha=0.02, k=3.0):
        x = np.ascontiguousarray(x, dtype=np.float64)      # 保证内存连续、类型是 double，C++ 才能直接读
        out = np.zeros(2)
        lib.path_pnl(x.ctypes.data_as(dp), len(x), alpha, k, out.ctypes.data_as(dp))
        return float(out[0]), int(out[1])
    return f


if __name__ == "__main__":
    print("GIL 开着吗:", getattr(sys, "_is_gil_enabled", lambda: True)())
    n = 10_000_000
    print("求和 Python 循环 %.3f 秒, numpy %.4f 秒" % (timeit(sum_loop, n, repeat=1)[0], timeit(sum_numpy, n)[0]))
    x = prices(2_000_000, 7)
    t, r = timeit(path_pnl, x.tolist(), repeat=1)
    print("路径依赖循环:", r, "%.3f 秒" % t)
    print("内存（字节）: list, numpy, 理论最小:", memory_sizes())
    print("每次函数调用的开销 %.1f ns" % call_overhead())
    print("单次处理耗时分位数（纳秒）:", latency_jitter())
    print("线程 1 个 %.3f 秒, 2 个 %.3f 秒" % (gil_threads(1), gil_threads(2)))
