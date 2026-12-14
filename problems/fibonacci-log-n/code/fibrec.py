"""朴素递归的调用次数（上下界）和黄金比例公式的几个缺点。只用来核对页面。"""
import math


def naive_calls(n):
    """朴素递归 fib(n) = fib(n − 1) + fib(n − 2) 一共被调用多少次（含最外层），用递推算，不真的递归。"""
    a, b = 1, 1  # T(0), T(1)
    if n == 0:
        return 1
    for _ in range(n - 1):
        a, b = b, a + b + 1
    return b


def naive_calls_direct(n, counter=None):
    """真的递归一遍，数调用次数（n 小时用来核对）。"""
    if counter is None:
        counter = [0]
    counter[0] += 1
    if n < 2:
        return n, counter[0]
    naive_calls_direct(n - 1, counter)
    naive_calls_direct(n - 2, counter)
    return None, counter[0]


def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def binet_overflow_n():
    """φⁿ 超出双精度范围的最小 n。"""
    phi = (1 + 5 ** 0.5) / 2
    n = 1
    while True:
        try:
            v = phi ** n
        except OverflowError:
            return n
        if math.isinf(v):
            return n
        n += 1


def bits_needed(n):
    """F(n) 的二进制位数：要精确算出它，浮点的有效位至少要这么多。"""
    return fib(n).bit_length()
