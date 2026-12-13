"""100 面和 25 面骰子，收入是两者中较小的。只用来核对页面里的手算。"""
from fractions import Fraction as F


def expected_min(a=100, b=25):
    """E[min] = Σ_k P(min ≥ k) = Σ_k P(X ≥ k) P(Y ≥ k)。"""
    return sum(F(a - k + 1, a) * F(b - k + 1, b) for k in range(1, min(a, b) + 1))


def brute(a=100, b=25):
    return F(sum(min(x, y) for x in range(1, a + 1) for y in range(1, b + 1)), a * b)


def shortfall(a=100, b=25):
    """E[Y] − E[min] = E[(Y − X)⁺]：X 比 Y 小时少拿的部分。"""
    return F(b + 1, 2) - expected_min(a, b)
