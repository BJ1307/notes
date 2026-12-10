"""第 65 题：按成交额（price × volume）取 top K 个 ticker；同一个 ticker 多次出现时取它的最大值，返回的 ticker 不重复。

三种实现，结果必须完全一样：
  topk_brute       最直白：先算每个 ticker 的最大成交额，全部排序，取前 K 个（用来做对照）
  topk_two_pass    第一遍用字典记每个 ticker 的最大值，第二遍用大小为 K 的堆挑出前 K 个：O(n + U log K)
  topk_streaming   面试提示里的做法：只保存当前的前 K 名（有序集合 + 字典），一条一条地处理：O(n log K)，内存 O(K)
排名规则（让答案唯一）：成交额大的在前；成交额相同，ticker 字典序小的在前；同一个 ticker 的最大值出现多次时，保留第一次出现的那条。
"""
import heapq
from bisect import bisect_left, insort
from typing import NamedTuple


class TradingEvent(NamedTuple):
    ticker: str
    price: int
    volume: int


def notional(e):
    """Python 的整数不会溢出；C++ 里要先转成 long long 再乘。"""
    return e.price * e.volume


def rank_key(v, ticker):
    """越"好"的 key 越小：先按成交额从大到小，再按 ticker 从小到大。"""
    return (-v, ticker)


def topk_brute(events, K):
    best = {}
    for e in events:
        if e.ticker not in best or notional(e) > notional(best[e.ticker]):
            best[e.ticker] = e                     # 严格大于才替换：相同最大值保留第一次出现的
    ranked = sorted(best.values(), key=lambda e: rank_key(notional(e), e.ticker))
    return ranked[:K]


def topk_two_pass(events, K):
    best = {}
    for e in events:                               # 第一遍：每个 ticker 的最大值，O(n)
        b = best.get(e.ticker)
        if b is None or notional(e) > notional(b):
            best[e.ticker] = e
    # 第二遍：U 个 ticker 里挑前 K 个。nsmallest 内部维护一个大小为 K 的堆，O(U log K)
    return heapq.nsmallest(K, best.values(), key=lambda e: rank_key(notional(e), e.ticker))


def topk_streaming(events, K, trace=None):
    """有序列表 keys 存当前前 K 名的 (−成交额, ticker)，从好到坏排列（最后一个是最差的，即门槛）；
    字典 inside 记录"在榜上的 ticker → (成交额, 对应的那条事件)"。trace 不为 None 时记录每一步的榜单。"""
    if K == 0:
        return []
    keys = []
    inside = {}
    for i, e in enumerate(events):
        v, t = notional(e), e.ticker
        if t in inside:                            # 情况 1：这个 ticker 已经在榜上
            old_v, _ = inside[t]
            if v > old_v:                          # 新的更大：删掉旧的，插入新的
                keys.pop(bisect_left(keys, rank_key(old_v, t)))
                insort(keys, rank_key(v, t))
                inside[t] = (v, e)
        elif len(keys) < K:                        # 情况 2：榜没满，直接上榜
            insort(keys, rank_key(v, t))
            inside[t] = (v, e)
        elif rank_key(v, t) < keys[-1]:            # 情况 3：榜满了，比门槛（最差的那个）好：挤掉门槛
            _, worst_t = keys.pop()
            del inside[worst_t]
            insort(keys, rank_key(v, t))
            inside[t] = (v, e)
        # 情况 4：不比门槛好，什么也不做——即使这个 ticker 以前被挤出过，它的最大值也不可能进前 K
        if trace is not None:
            trace.append((i, e, [(k[1], -k[0]) for k in keys]))
    return [inside[t][1] for _, t in keys]


def random_events(n, n_tickers, seed, max_price=200, max_volume=50):
    """可复现的随机事件：价格和数量取小范围，故意制造很多相同的成交额来测试并列。"""
    import numpy as np
    rng = np.random.default_rng(seed)
    tick = rng.integers(0, n_tickers, n)
    price = rng.integers(1, max_price + 1, n)
    vol = rng.integers(1, max_volume + 1, n)
    return [TradingEvent(f"T{t:05d}", int(p), int(v)) for t, p, v in zip(tick, price, vol)]


def int32_product(p, v):
    """模拟 C++ 里 int × int 的溢出（实际是未定义行为，常见的结果是按 2^32 取模后的补码）。"""
    x = (p * v) & 0xFFFFFFFF
    return x - (1 << 32) if x >= (1 << 31) else x


EXAMPLE = [TradingEvent("a", 10, 10), TradingEvent("b", 30, 5), TradingEvent("c", 20, 6), TradingEvent("a", 100, 100),
           TradingEvent("d", 15, 9), TradingEvent("b", 1, 1), TradingEvent("e", 40, 4), TradingEvent("c", 31, 5),
           TradingEvent("g", 31, 5), TradingEvent("f", 12, 10)]


if __name__ == "__main__":
    for f in (topk_brute, topk_two_pass, topk_streaming):
        print(f.__name__, [(e.ticker, notional(e)) for e in f(EXAMPLE, 3)])
