"""考场版：LeetCode 121（只买卖一次）和 122（任意多次，最多持有一股）。

输入（标准输入）：第一个数是天数 n，后面 n 个价格。输出两行：第 I 题的答案、第 II 题的答案。
"""
import sys


def max_profit_1(prices):
    lo = float("inf")                   # 到今天为止的最低价
    best = 0                            # 不交易时利润是 0
    for x in prices:
        lo = min(lo, x)                 # 先更新最低价
        best = max(best, x - lo)        # 再算今天卖出的利润
    return best


def max_profit_2(prices):
    return sum(max(0, b - a) for a, b in zip(prices, prices[1:]))   # 只加上涨的那几天


def main():
    tok = sys.stdin.read().split()
    n = int(tok[0])
    prices = [int(x) for x in tok[1:1 + n]]
    print(max_profit_1(prices))
    print(max_profit_2(prices))


if __name__ == "__main__":
    main()
