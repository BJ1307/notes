"""第 n 个 Fibonacci 数：O(n) 循环、Binet 公式的浮点误差、O(log n) 的三种写法。只用来核对页面里的手算。"""
from math import sqrt

PHI = (1 + sqrt(5)) / 2


def fib_loop(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def binet_float(n):
    """Binet 公式 F(n) = (φⁿ − ψⁿ)/√5，浮点计算再四舍五入。"""
    return round(PHI ** n / sqrt(5))


def first_binet_failure(limit=200):
    for n in range(limit):
        if binet_float(n) != fib_loop(n):
            return n
    return None


def phi_power_trace(n):
    """把 φⁿ 写成 a + bφ（φ² = φ + 1），记录二进制快速幂每一步：(剩余的 n, 这一位, base, result)。"""
    def mul(x, y):
        a, b = x
        c, d = y
        return (a * c + b * d, a * d + b * c + b * d)
    result, base, steps = (1, 0), (0, 1), []
    while n > 0:
        bit = n & 1
        if bit:
            result = mul(result, base)
        steps.append((n, bit, base, result))
        base = mul(base, base)
        n >>= 1
    return steps


def mul_count(n):
    """二进制快速幂里 mul 被调用的次数 = 二进制位数 + 1 的个数。"""
    return n.bit_length() + bin(n).count("1") if n > 0 else 0


def mat_mul(A, B):
    return [[A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]],
            [A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]]]


def fib_matrix(n):
    """[[1, 1], [1, 0]]ⁿ = [[F(n+1), F(n)], [F(n), F(n−1)]]。"""
    R, Q = [[1, 0], [0, 1]], [[1, 1], [1, 0]]
    while n > 0:
        if n & 1:
            R = mat_mul(R, Q)
        Q = mat_mul(Q, Q)
        n >>= 1
    return R[0][1]


def fib_mod(n, m):
    """快速倍增，结果对 m 取模：真正的 O(log n)（每步都是固定大小的整数）。"""
    def pair(k):
        if k == 0:
            return (0, 1)
        a, b = pair(k >> 1)
        c = a * (2 * b - a) % m
        d = (a * a + b * b) % m
        return (d, (c + d) % m) if k & 1 else (c, d)
    return pair(n)[0]
