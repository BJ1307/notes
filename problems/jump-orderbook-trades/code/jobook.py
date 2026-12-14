"""第 358 题的核对：照字面实现的参考订单簿、按价格档位的数组实现、随机消息流、计时。"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from jobook_exam import OrderBook  # noqa: E402


class LiteralBook:
    """照题面字面实现，不做任何优化：
    每档只存在字典里；成交时把对手方里“价格不比成交价差”的档位全部拿出来，
    按“离成交价的距离”从远到近排序，依次吃掉。"""

    def __init__(self):
        self.side = {"buy": {}, "sell": {}}

    def update(self, side, price, qty):
        d = self.side[side]
        if qty > 0:
            d[price] = qty
        else:
            d.pop(price, None)

    def trade(self, side, price, qty):
        opp = self.side["sell" if side == "buy" else "buy"]
        ok = [p for p in opp if (p <= price if side == "buy" else p >= price)]
        for p in sorted(ok, key=lambda p: -abs(p - price)):
            if qty == 0:
                break
            take = min(qty, opp[p])
            opp[p] -= take
            qty -= take
            if opp[p] == 0:
                del opp[p]
        return qty

    def best(self, side):
        d = self.side[side]
        if not d:
            return None
        p = max(d) if side == "buy" else min(d)
        return p, d[p]

    def depth(self, side, n):
        d = self.side[side]
        ps = sorted(d, reverse=(side == "buy"))[:n]
        return [(p, d[p]) for p in ps]


class TickBook:
    """价格是整数档位、范围已知时：用数组按档位存数量，最优价用一个指针维护。"""

    def __init__(self, lo, hi):
        self.lo = lo
        self.q = {"buy": np.zeros(hi - lo + 1, dtype=np.int64), "sell": np.zeros(hi - lo + 1, dtype=np.int64)}
        self.bestidx = {"buy": -1, "sell": hi - lo + 1}

    def update(self, side, price, qty):
        i = price - self.lo
        a = self.q[side]
        a[i] = qty
        if side == "buy":
            if qty > 0 and i > self.bestidx["buy"]:
                self.bestidx["buy"] = i
            while self.bestidx["buy"] >= 0 and a[self.bestidx["buy"]] == 0:
                self.bestidx["buy"] -= 1
        else:
            if qty > 0 and i < self.bestidx["sell"]:
                self.bestidx["sell"] = i
            while self.bestidx["sell"] < len(a) and a[self.bestidx["sell"]] == 0:
                self.bestidx["sell"] += 1

    def best(self, side):
        i = self.bestidx[side]
        a = self.q[side]
        if i < 0 or i >= len(a):
            return None
        return i + self.lo, int(a[i])

    def trade(self, side, price, qty):
        opp = "sell" if side == "buy" else "buy"
        while qty > 0:
            b = self.best(opp)
            if b is None or ((b[0] > price) if side == "buy" else (b[0] < price)):
                break
            take = min(qty, b[1])
            self.update(opp, b[0], b[1] - take)
            qty -= take
        return qty


def demo_book():
    """页面里手算用的盘口。"""
    ob = OrderBook()
    for side, p, q in (("buy", 99, 2), ("buy", 98, 6), ("buy", 97, 4), ("sell", 101, 5), ("sell", 102, 3), ("sell", 103, 4)):
        ob.update(side, p, q)
    return ob


def random_stream(n, seed, mid=1000, width=30):
    """随机消息：约 80% 是挂单更新（包括把数量改成 0），20% 是成交。
    买单价格在 mid 以下、卖单在 mid 以上，所以不会出现交叉的盘口。"""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        side = "buy" if rng.random() < 0.5 else "sell"
        if rng.random() < 0.8:
            off = int(rng.integers(1, width))
            price = mid - off if side == "buy" else mid + off
            qty = int(rng.integers(0, 6)) if rng.random() < 0.7 else 0
            out.append(("U", side, price, qty))
        else:
            off = int(rng.integers(1, width))
            price = mid + off if side == "buy" else mid - off
            out.append(("T", side, price, int(rng.integers(1, 15))))
    return out


def compare_on_stream(n=3000, seed=0):
    """三种实现在同一条消息流上逐条比较：最优价、前 5 档、成交剩余量。返回不一致的次数。"""
    a, b, c = OrderBook(), LiteralBook(), TickBook(900, 1100)
    bad = 0
    for kind, side, price, qty in random_stream(n, seed):
        if kind == "U":
            a.update(side, price, qty); b.update(side, price, qty); c.update(side, price, qty)
        else:
            ra, rb, rc = a.trade(side, price, qty), b.trade(side, price, qty), c.trade(side, price, qty)
            bad += not (ra == rb == rc)
        for s in ("buy", "sell"):
            bad += not (a.best(s) == b.best(s) == c.best(s))
            bad += a.depth(s, 5) != b.depth(s, 5)
    return bad


def time_ops(levels_list=(100, 1_000, 10_000, 100_000), ops=20_000, seed=0):
    """先在每边放 L 档，再做 ops 次“随机改一档（一半是新档、一半是删档）+ 查最优价”。返回每次操作的微秒数。"""
    res = {}
    for L in levels_list:
        rng = np.random.default_rng(seed)
        prices = rng.choice(np.arange(1, 4 * L), size=L, replace=False) + 10 * L
        newp = rng.integers(1, 4 * L, ops) + 10 * L
        delp = rng.choice(prices, ops)
        row = {}
        impls = [("dict + 有序数组（考场代码）", OrderBook), ("每次查最优价都扫一遍", LiteralBook),
                 ("按档位的数组", lambda: TickBook(int(10 * L), int(14 * L) + 1))]
        for name, mk in impls:
            if name == "每次查最优价都扫一遍" and L > 10_000:
                continue
            ob = mk()
            for p in prices:
                ob.update("sell", int(p), 1)
            n_ops = ops if name != "每次查最优价都扫一遍" else max(200, ops // max(1, L // 100))
            t = time.perf_counter()
            for i in range(n_ops):
                ob.update("sell", int(newp[i]), 1)
                ob.update("sell", int(delp[i]), 0)
                ob.best("sell")
            row[name] = (time.perf_counter() - t) / n_ops * 1e6
        res[L] = row
    return res
