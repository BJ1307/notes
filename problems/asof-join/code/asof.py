"""第 80 题：as-of join。表里每一行有一个时间戳和若干列；查询 (t0, {列: 值, …})，
返回满足"时间戳 ≤ t0 并且这些列都等于给定值"的最新一行（时间戳相同取后插入的）。

  BruteTable        每次查询从后往前扫：O(n)，用来对拍
  AsofTable         按"查询用到的列的集合"懒惰地建索引：键 = 这些列的取值拼起来，值 = 按时间排好的 (ts, 行号)
                    查询：哈希找到这个键的列表，二分找最后一个 ts ≤ t0：O(log n)
                    插入：对每个已经建好的索引，把新行放进对应键的列表（时间递增到达时是 O(1) 追加）
  asof_join_sweep   离线批量：把行和查询一起按时间排序扫一遍，维护"每个键最新的一行"，O((n + q) log(n + q))
  asof_lookup       在一条排好序的时间线上找：往前（backward）、往后（forward）、最近（nearest），可加容忍度
随机数据用 splitmix64，和 C++ 版本逐行相同。
"""
from bisect import bisect_left, bisect_right, insort

import numpy as np

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)
SEP = "\x1f"                                     # 拼键用的分隔符，不会出现在数据里


def uniforms01(seed, n):
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) * 2.0 ** -53


class BruteTable:
    def __init__(self):
        self.rows = []                           # (ts, cols)

    def insert(self, ts, cols):
        self.rows.append((ts, list(cols)))

    def query(self, t0, eq):
        best = None
        for i, (ts, cols) in enumerate(self.rows):
            if ts <= t0 and all(cols[c] == v for c, v in eq):
                if best is None or ts >= self.rows[best][0]:     # 时间相同取后插入的
                    best = i
        return best


class AsofTable:
    def __init__(self):
        self.rows = []
        self.index = {}                          # 列集合（排好序的元组）→ {键: [(ts, 行号), …]}

    def _key(self, cols, colset):
        return SEP.join(cols[c] for c in colset)

    def insert(self, ts, cols):
        i = len(self.rows)
        self.rows.append((ts, list(cols)))
        for colset, idx in self.index.items():   # 更新所有已经建好的索引
            lst = idx.setdefault(self._key(cols, colset), [])
            if not lst or lst[-1][0] <= ts:
                lst.append((ts, i))              # 按时间到达：直接追加
            else:
                insort(lst, (ts, i))             # 乱序到达：插到正确位置（(ts, 行号) 保证时间相同时按插入顺序）

    def _build(self, colset):
        idx = {}
        for i, (ts, cols) in enumerate(self.rows):
            idx.setdefault(self._key(cols, colset), []).append((ts, i))
        for lst in idx.values():
            lst.sort()
        self.index[colset] = idx
        return idx

    def query(self, t0, eq):
        eq = sorted(eq)
        colset = tuple(c for c, _ in eq)
        idx = self.index.get(colset) or self._build(colset)
        lst = idx.get(SEP.join(v for _, v in eq))
        if not lst:
            return None
        pos = bisect_right(lst, (t0, float("inf"))) - 1    # 最后一个 ts ≤ t0 的位置
        return lst[pos][1] if pos >= 0 else None


def asof_join_sweep(rows, queries, by):
    """rows: [(ts, cols)]；queries: [(t0, 值的元组)]，按列 by 匹配。返回每个查询对应的行号。"""
    events = [(ts, 0, i) for i, (ts, _) in enumerate(rows)] + [(t0, 1, j) for j, (t0, _) in enumerate(queries)]
    events.sort()                                # 时间相同时先处理行（0 < 1），保证 ts ≤ t0 的行都已经进来
    latest, out = {}, [None] * len(queries)
    for _, kind, k in events:
        if kind == 0:
            latest[tuple(rows[k][1][c] for c in by)] = k
        else:
            out[k] = latest.get(tuple(queries[k][1]))
    return out



def asof_lookup(lst, t0, direction="backward", tol=None, exact=True):
    """lst 是按 (ts, 行号) 排好的时间线。
    backward：最后一个 ts ≤ t0（exact=False 时要求 ts < t0），时间相同取后插入的；
    forward：第一个 ts ≥ t0（exact=False 时要求 ts > t0），时间相同取先插入的；
    nearest：两者里离 t0 近的那个，一样近取 backward 的；
    tol：找到的行和 t0 相差超过 tol 就当作没有。"""
    inf = float("inf")
    def back():
        p = (bisect_right(lst, (t0, inf)) if exact else bisect_left(lst, (t0, -inf))) - 1
        return lst[p] if p >= 0 else None
    def fwd():
        p = bisect_left(lst, (t0, -inf)) if exact else bisect_right(lst, (t0, inf))
        return lst[p] if p < len(lst) else None
    if direction == "backward":
        e = back()
    elif direction == "forward":
        e = fwd()
    else:
        b, f = back(), fwd()
        e = b if f is None or (b is not None and t0 - b[0] <= f[0] - t0) else f
    if e is None or (tol is not None and abs(e[0] - t0) > tol):
        return None
    return e[1]

SYMBOLS = ["AAPL", "MSFT", "NVDA", "AMZN", "META"]
VENUES = ["NYSE", "NASDAQ", "BATS", "IEX"]
SIDES = ["B", "S"]


def random_rows(n, seed, shuffle_frac=0.0):
    """n 行：时间戳大致递增（每行加 0..9），列 = (代码, 交易所, 方向, 数量)。shuffle_frac 比例的行时间戳被打乱。"""
    u = uniforms01(seed, 6 * n)
    rows, ts = [], 0
    for i in range(n):
        ts += int(u[6 * i] * 10)
        t = ts if u[6 * i + 5] >= shuffle_frac else max(0, ts - int(u[6 * i + 4] * 200))
        rows.append((t, [SYMBOLS[int(u[6 * i + 1] * 5)], VENUES[int(u[6 * i + 2] * 4)], SIDES[int(u[6 * i + 3] * 2)], str(100 * (1 + int(u[6 * i + 4] * 5)))]))
    return rows


def random_queries(q, seed, t_max):
    u = uniforms01(seed, 6 * q)
    out = []
    for j in range(q):
        t0 = int(u[6 * j] * t_max)
        kind = int(u[6 * j + 1] * 3)             # 三种查询：按代码；按代码+交易所；按代码+方向
        eq = [(0, SYMBOLS[int(u[6 * j + 2] * 5)])]
        if kind == 1:
            eq.append((1, VENUES[int(u[6 * j + 3] * 4)]))
        elif kind == 2:
            eq.append((2, SIDES[int(u[6 * j + 4] * 2)]))
        out.append((t0, eq))
    return out


def run(rows, queries, table_cls):
    """先插入全部行，再回答全部查询。"""
    t = table_cls()
    for ts, cols in rows:
        t.insert(ts, cols)
    return [t.query(t0, eq) for t0, eq in queries]


if __name__ == "__main__":
    rows = [(1, ["AAPL", "NYSE"]), (3, ["AAPL", "BATS"]), (5, ["MSFT", "NYSE"]), (7, ["AAPL", "NYSE"]), (7, ["AAPL", "NYSE"])]
    t = AsofTable()
    for ts, c in rows:
        t.insert(ts, c)
    for q in [(6, [(0, "AAPL")]), (6, [(0, "AAPL"), (1, "NYSE")]), (7, [(0, "AAPL"), (1, "NYSE")]), (0, [(0, "AAPL")]), (9, [(1, "IEX")])]:
        print(q, "→", t.query(*q))
    R = random_rows(3000, 1, 0.1)
    Q = random_queries(2000, 2, R[-1][0] + 50)
    a, b = run(R, Q, AsofTable), run(R, Q, BruteTable)
    print("对拍一致:", a == b, sum(x is None for x in a))
