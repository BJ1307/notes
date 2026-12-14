"""第 70 题：LeetCode 121 / 122 买卖股票的最佳时机 I、II，以及两个推广：带手续费（LeetCode 714）、最大回撤。

  one_transaction     I：最多买卖一次。从左往右扫，记住"到目前为止的最低价"，每天算"今天卖出能赚多少"
  unlimited           II：可以买卖任意多次（手里最多一股）。答案 = 所有上涨日的涨幅之和
  with_fee            II 加上每笔交易的手续费：两个状态（空仓的最多现金、持仓的最多现金）的动态规划
  max_drawdown        和 I 对称：记住"到目前为止的最高点"，每天算"从最高点跌了多少"
"""


def one_transaction(p):
    """返回 (最大利润, 买入日, 卖出日)；不交易时利润 0，日期为 None。"""
    best, buy, sell = 0, None, None
    lo, lo_day = float("inf"), None
    for t, x in enumerate(p):
        if x < lo:
            lo, lo_day = x, t                  # 更低的买点
        elif x - lo > best:
            best, buy, sell = x - lo, lo_day, t
    return best, buy, sell


def one_transaction_brute(p):
    best = 0
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            best = max(best, p[j] - p[i])
    return best


def unlimited(p):
    """返回 (最大利润, 交易列表)。交易 = 每一段连续上涨的 (谷底日, 峰顶日)。"""
    profit = sum(max(0, b - a) for a, b in zip(p, p[1:]))
    trades, t, n = [], 0, len(p)
    while t < n - 1:
        while t < n - 1 and p[t + 1] <= p[t]:
            t += 1                             # 往下走到谷底
        s = t
        while t < n - 1 and p[t + 1] > p[t]:
            t += 1                             # 往上走到峰顶
        if t > s:
            trades.append((s, t))
    return profit, trades


def unlimited_brute(p):
    """枚举每一天"持仓还是空仓"（2^(n−1) 种），持仓那天赚第二天的涨跌。只用于小 n 的对照。"""
    n, best = len(p), 0
    for mask in range(1 << max(n - 1, 0)):
        best = max(best, sum(p[t + 1] - p[t] for t in range(n - 1) if mask >> t & 1))
    return best


def with_fee(p, fee):
    """cash：今天结束时空仓的最多现金；hold：今天结束时持有一股的最多现金。买入时付手续费。"""
    cash, hold = 0.0, -float("inf")
    for x in p:
        cash, hold = max(cash, hold + x), max(hold, cash - x - fee)
    return cash


def max_drawdown(v):
    """返回 (最大回撤, 高点日, 低点日)。回撤 = 之前的最高点 − 现在。"""
    best, peak, peak_day, a, b = 0.0, -float("inf"), None, None, None
    for t, x in enumerate(v):
        if x > peak:
            peak, peak_day = x, t
        elif peak - x > best:
            best, a, b = peak - x, peak_day, t
    return best, a, b


def with_fee_brute(p, fee):
    """枚举每一天"持仓还是空仓"，每次从空仓变成持仓（买入）付一次手续费。只用于小 n 的对照。"""
    n, best = len(p), 0
    for mask in range(1 << max(n - 1, 0)):
        hold = [mask >> t & 1 for t in range(n - 1)]
        gain = sum(p[t + 1] - p[t] for t in range(n - 1) if hold[t])
        buys = sum(1 for t in range(n - 1) if hold[t] and (t == 0 or not hold[t - 1]))
        best = max(best, gain - fee * buys)
    return best


def at_most_k(p, k):
    """最多 k 笔交易（LeetCode 188）：buy[j] = 已经开始第 j 笔、手里持仓时的最多现金；sell[j] = 已经卖完第 j 笔时的最多现金。"""
    buy = [-float("inf")] * (k + 1)
    sell = [0.0] * (k + 1)
    for x in p:
        for j in range(1, k + 1):
            buy[j] = max(buy[j], sell[j - 1] - x)      # 今天买入第 j 笔
            sell[j] = max(sell[j], buy[j] + x)         # 今天卖出第 j 笔
    return sell[k]


def at_most_k_brute(p, k):
    """枚举持仓方案，只保留"连续持仓的段数"不超过 k 的。"""
    n, best = len(p), 0
    for mask in range(1 << max(n - 1, 0)):
        hold = [mask >> t & 1 for t in range(n - 1)]
        segs = sum(1 for t in range(n - 1) if hold[t] and (t == 0 or not hold[t - 1]))
        if segs <= k:
            best = max(best, sum(p[t + 1] - p[t] for t in range(n - 1) if hold[t]))
    return best


def max_drawdown_brute(v):
    best = 0
    for i in range(len(v)):
        for j in range(i + 1, len(v)):
            best = max(best, v[i] - v[j])
    return best


def random_walk(n, seed, step=1.0, start=100.0):
    import numpy as np
    rng = np.random.default_rng(seed)
    return start + np.cumsum(rng.normal(0, step, n))


if __name__ == "__main__":
    print("I :", one_transaction([7, 1, 5, 3, 6, 4]))       # 5（第 1 天买 1，第 4 天卖 6）
    print("II:", unlimited([7, 1, 5, 3, 6, 4]))             # 7（1→5 赚 4，3→6 赚 3）
    print("手续费 2:", with_fee([1, 3, 2, 8, 4, 9], 2))     # 8（LeetCode 714 的例子）
