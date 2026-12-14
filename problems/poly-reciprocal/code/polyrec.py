"""第 82 题：p 是次数不超过 99 的多项式，p(n) = 1/n（n = 1, 2, …, 100），求 p(101)。答案 0。

一般地：次数不超过 N − 1、过 N 个点 (n, 1/n) 的多项式唯一，记为 p_N。
  q(x) = x·p_N(x) − 1 次数不超过 N，以 1..N 为根，q(0) = −1  ⇒  q(x) = −∏(x − k)/N!·(−1)^N
  ⇒ p_N(x) = (1 − ∏_{k=1}^{N} (1 − x/k)) / x，  p_N(N + 1) = (1 − (−1)^N) / (N + 1)

  lagrange_exact(N, x)    用分数做拉格朗日插值，完全精确（金标准）
  closed_form(N, x)       上面的公式，也用分数
  by_differences(N)       第二种解法：N 阶差分把次数 < N 的多项式消成 0，解出 p(N+1)
  float_lagrange(N, x)    同样的拉格朗日公式，但用浮点数：大数相减，精度全丢
  float_polyfit(N, x)     numpy.polyfit 解范德蒙德方程组：病态，结果是噪声
  lagrange_modp(N, x)     同样的拉格朗日公式，在模素数 P 下精确计算（不需要大数）
  lagrange_points(xs, ys, x)   一般的精确插值：用来验证变体
  rounded_data(N, x)      数据先舍入成 double、之后全用精确分数：问题本身就病态
"""
from fractions import Fraction
from math import comb

import numpy as np


def lagrange_exact(N, x):
    x = Fraction(x)
    total = Fraction(0)
    for k in range(1, N + 1):
        term = Fraction(1, k)                         # y_k = 1/k
        for j in range(1, N + 1):
            if j != k:
                term *= (x - j) / Fraction(k - j)     # 基函数 L_k(x)：在 k 处为 1，在其他节点为 0
        total += term
    return total


def closed_form(N, x):
    x = Fraction(x)
    if x == 0:
        return sum(Fraction(1, k) for k in range(1, N + 1))   # x → 0 的极限：调和数 H_N
    prod = Fraction(1)
    for k in range(1, N + 1):
        prod *= 1 - x / k
    return (1 - prod) / x


def answer(N):
    return Fraction(1 - (-1) ** N, N + 1)


def by_differences(N):
    """次数 ≤ N − 1 的多项式，N 阶前向差分恒为 0：Σ_{j=0}^{N} (−1)^{N−j} C(N, j) p(1 + j) = 0。
    j = N 这一项就是 p(N + 1)（系数 1），其余 p(1 + j) = 1/(1 + j) 已知。"""
    s = sum((-1) ** (N - j) * comb(N, j) * Fraction(1, 1 + j) for j in range(N))
    return -s


def float_lagrange(N, x):
    total = 0.0
    for k in range(1, N + 1):
        term = 1.0 / k
        for j in range(1, N + 1):
            if j != k:
                term *= (x - j) / (k - j)
        total += term
    return total


def float_lagrange_terms(N, x):
    """拉格朗日公式的每一项 y_k·L_k(x)：正负交替、最大的有 10^28 那么大，加起来却是 0。"""
    out = []
    for k in range(1, N + 1):
        term = 1.0 / k
        for j in range(1, N + 1):
            if j != k:
                term *= (x - j) / (k - j)
        out.append(term)
    return np.array(out)


def float_polyfit(N, x):
    import warnings
    xs = np.arange(1, N + 1, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = np.polyfit(xs, 1 / xs, N - 1)
    return float(np.polyval(c, x))


def vandermonde_cond(N):
    xs = np.arange(1, N + 1, dtype=float)
    return float(np.linalg.cond(np.vander(xs, N)))



P = 998244353                                       # 一个常用的大素数


def lagrange_modp(N, x, P=P):
    """在模 P 下做拉格朗日插值：除法换成乘以逆元 b^(P−2)（费马小定理）。"""
    total = 0
    for k in range(1, N + 1):
        num, den = pow(k, P - 2, P), 1              # y_k = 1/k 也是一个逆元
        for j in range(1, N + 1):
            if j != k:
                num = num * ((x - j) % P) % P
                den = den * ((k - j) % P) % P
        total = (total + num * pow(den, P - 2, P)) % P
    return total


def to_modp(fr, P=P):
    """把精确分数 a/b 换成 a · b^(−1) mod P，用来和 lagrange_modp 对比。"""
    return fr.numerator % P * pow(fr.denominator % P, P - 2, P) % P


def lagrange_points(xs, ys, x):
    """过点 (xs[i], ys[i]) 的插值多项式在 x 处的精确值。"""
    x = Fraction(x)
    total = Fraction(0)
    for k, (xk, yk) in enumerate(zip(xs, ys)):
        term = Fraction(yk)
        for j, xj in enumerate(xs):
            if j != k:
                term *= (x - xj) / Fraction(xk - xj)
        total += term
    return total


def rounded_data(N, x):
    """把 y_k = 1/k 先舍入成 double，之后全部用精确分数：只因为输入有 10^-16 的相对误差，结果就差了很多。"""
    return lagrange_points(range(1, N + 1), [Fraction(1.0 / k) for k in range(1, N + 1)], x)


def amplification(N, x):
    """输入的相对误差最多被放大多少：Σ |y_k · L_k(x)|。乘以 2^-53 就是 double 舍入能造成的误差上限。"""
    return float(np.abs(float_lagrange_terms(N, x)).sum())

if __name__ == "__main__":
    print("p(101) =", lagrange_exact(100, 101), closed_form(100, 101), by_differences(100))
    for N in range(1, 8):
        print(N, lagrange_exact(N, N + 1), answer(N))
    print("p(102) =", closed_form(100, 102), " p(0) = H_100 ≈", float(closed_form(100, 0)))
    print("浮点拉格朗日:", float_lagrange(100, 101), " polyfit:", float_polyfit(100, 101), " cond:", vandermonde_cond(100))
    t = float_lagrange_terms(100, 101)
    print("最大的一项:", np.abs(t).max(), " 和:", t.sum())
