"""第 89 题：尾递归。

尾调用：函数做的最后一件事是"调用另一个函数并原样返回它的结果"。递归调用是尾调用时叫尾递归。
尾调用优化（TCO）：既然调用之后当前这一层什么都不用做了，就可以直接复用当前的栈帧（等价于一个循环），
栈不随递归深度增长。CPython 不做这个优化；C++ 标准不保证，但 GCC/Clang 在 -O2 下通常会做。

  sum_plain(n)            n + sum_plain(n−1)：不是尾递归——递归回来以后还要做一次加法
  sum_tail(n, acc)        sum_tail(n−1, acc+n)：尾递归——把"还没做的加法"提前放进累加器 acc
  sum_loop(n)             把尾递归机械地改写成循环：参数变成循环变量
  trampoline(f, *args)    蹦床：函数不直接递归，而是返回"下一步要做的事"（一个无参函数），由外面的循环一步步执行
  fact_tail / gcd         另外两个尾递归的例子
  depth_reached(f, n)     递归最深时栈上有多少层（用 sys._getframe 数）
  bisect_max(ok, lo, hi)  二分查找"还能成功"的最大深度（Python 和 C++ 的实验都用它）
  max_depth_ok(f)         在默认的递归上限下，能跑多深而不报 RecursionError
"""
import sys


def sum_plain(n):
    if n == 0:
        return 0
    return n + sum_plain(n - 1)            # 调用回来之后还要加 n：这一层必须等着


def sum_tail(n, acc=0):
    if n == 0:
        return acc
    return sum_tail(n - 1, acc + n)        # 最后一步就是调用本身：尾调用


def sum_loop(n):
    acc = 0
    while n != 0:                          # 尾递归 → 循环：每次"递归"就是更新参数再回到开头
        n, acc = n - 1, acc + n
    return acc


def fact_tail(n, acc=1):
    return acc if n <= 1 else fact_tail(n - 1, acc * n)


def gcd(a, b):
    return a if b == 0 else gcd(b, a % b)  # 欧几里得算法天然是尾递归


def sum_tramp(n, acc=0):
    """蹦床版本：不直接调用自己，而是返回一个"之后再调用"的 lambda。"""
    if n == 0:
        return acc
    return lambda: sum_tramp(n - 1, acc + n)


def trampoline(f, *args):
    r = f(*args)
    while callable(r):                     # 只要返回的还是"下一步"，就在循环里执行它
        r = r()
    return r                               # 栈深度始终只有一两层



CALLS = [0]


def fib_naive(n):
    """两次递归调用，都不在尾位置：调用次数随 n 指数增长。"""
    CALLS[0] += 1
    return n if n < 2 else fib_naive(n - 1) + fib_naive(n - 2)


def fib_tail(n, a=0, b=1):
    """两个累加器：a、b 是相邻的两个斐波那契数。每层一次调用，而且是尾调用。"""
    CALLS[0] += 1
    return a if n == 0 else fib_tail(n - 1, b, a + b)


def fib_loop(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def count_calls(f, n):
    CALLS[0] = 0
    v = f(n)
    return v, CALLS[0]

def stack_depth():
    """当前调用栈有多少层。"""
    d, fr = 0, sys._getframe()
    while fr is not None:
        d, fr = d + 1, fr.f_back
    return d


def depth_reached(kind, n):
    """在递归最深处（n = 0 那一层）记录栈的层数，减去调用前的层数，就是这次递归占用的层数。"""
    base = stack_depth()
    seen = []

    def plain(k):
        if k == 0:
            seen.append(stack_depth())
            return 0
        return k + plain(k - 1)

    def tail(k, acc=0):
        if k == 0:
            seen.append(stack_depth())
            return acc
        return tail(k - 1, acc + k)

    def tramp(k, acc=0):
        if k == 0:
            seen.append(stack_depth())
            return acc
        return lambda: tramp(k - 1, acc + k)

    if kind == "plain":
        plain(n)
    elif kind == "tail":
        tail(n)
    else:
        trampoline(tramp, n)
    return seen[0] - base


def bisect_max(ok, lo, hi):
    """ok(n) 对小的 n 成立、对大的 n 不成立时，二分查找使 ok(n) 成立的最大 n（假设 ok(lo) 成立）。"""
    while lo < hi:
        mid = (lo + hi + 1) // 2           # 往上取整，保证区间每次都缩小
        if ok(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def max_depth_ok(f, limit=1000):
    """在递归上限 limit 下，f(n) 不报 RecursionError 的最大 n。"""
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(limit)

    def ok(n):
        try:
            f(n)
            return True
        except RecursionError:
            return False

    try:
        return bisect_max(ok, 0, 10 * limit)
    finally:
        sys.setrecursionlimit(old)


if __name__ == "__main__":
    print(sum_plain(10), sum_tail(10), sum_loop(10), trampoline(sum_tramp, 10), fact_tail(10), gcd(84, 36))
    for kind in ("plain", "tail", "tramp"):
        print(kind, [depth_reached(kind, n) for n in (10, 100, 500)])
    print("默认上限下能跑多深：plain", max_depth_ok(sum_plain), " tail", max_depth_ok(sum_tail))
    print("蹦床跑一百万层：", trampoline(sum_tramp, 1_000_000))
