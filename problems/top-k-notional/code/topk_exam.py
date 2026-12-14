import heapq
import sys


def top_k(events, K):
    """events 是 (ticker, price, volume) 的列表；返回成交额最大的 K 个 ticker 各自最大的那条事件，从大到小。"""
    best = {}                                                        # ticker → 成交额最大的那条事件
    for e in events:
        t, p, v = e
        if t not in best or p * v > best[t][1] * best[t][2]:         # 严格更大才替换：并列保留第一次
            best[t] = e
    return heapq.nsmallest(K, best.values(), key=lambda e: (-e[1] * e[2], e[0]))   # 成交额大的在前，并列按 ticker


if __name__ == "__main__":                                           # 测试用：n K，然后 n 行 ticker price volume
    data = sys.stdin.read().split()
    n, K = int(data[0]), int(data[1])
    ev = [(data[2 + 3 * i], int(data[3 + 3 * i]), int(data[4 + 3 * i])) for i in range(n)]
    for t, p, v in top_k(ev, K):
        print(t, p, v)
