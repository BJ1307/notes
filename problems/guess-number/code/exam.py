"""考场上的写法：猜 1..11，每猜一次 1 美元，区间动态规划。"""
from fractions import Fraction as F
from functools import lru_cache


def solve(p):
    n = len(p)

    @lru_cache(None)
    def c(i, j):                      # 只剩 i..j 时还要付的期望钱（按原始概率加权）
        if i > j:
            return F(0)
        return sum(p[i - 1:j]) + min(c(i, r - 1) + c(r + 1, j) for r in range(i, j + 1))

    best = c(1, n)
    firsts = [r for r in range(1, n + 1) if sum(p) + c(1, r - 1) + c(r + 1, n) == best]
    return best, firsts


uni = [F(1, 11)] * 11
print("均匀：期望", solve(uni))                     # 3，第一次猜 4..8 都行
sk = [F(2, 5)] + [F(3, 50)] * 10
print("P(1)=0.4：期望", solve(sk))                  # 68/25 = 2.72，第一次猜 4 或 5
# 手算对比：先猜 1 是 0.4×1 + 0.06×(10 + 29) = 2.74；猜 4 是 1 + 0.70 + 1.02 = 2.72
print("先猜 1：", F(2, 5) + F(3, 50) * 39, "；先猜 4：", 1 + (F(2, 5) + F(3, 50) * 5) + F(3, 50) * 17)
