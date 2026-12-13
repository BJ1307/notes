"""稀疏向量的表示和内积；一个开放寻址哈希表；完美哈希（FKS）；生日问题。"""
from math import comb, exp, log, prod

import numpy as np

GOLD = 11400714819323198485          # ⌊2⁶⁴ / φ⌋，乘法哈希（Fibonacci hashing）的常数
MASK64 = (1 << 64) - 1


def random_sparse(n, s, rng, low=1):
    """长度 n、恰好 s 个非零元素的数组（numpy 版，用来测内存和建表时间）。"""
    a = np.zeros(n)
    idx = rng.choice(n, size=s, replace=False)
    a[idx] = rng.integers(low, 10, size=s) * rng.choice([-1, 1], size=s)
    return a


# ---------- 内积，顺便数步数 ----------

def dot_merge_count(ia, va, ib, vb):
    i = j = steps = 0
    s = 0.0
    while i < len(ia) and j < len(ib):
        steps += 1
        if ia[i] == ib[j]:
            s += va[i] * vb[j]; i += 1; j += 1
        elif ia[i] < ib[j]:
            i += 1
        else:
            j += 1
    return s, steps


def _bisect_count(a, x, lo):
    hi, steps = len(a), 0
    while lo < hi:
        steps += 1
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo, steps


def dot_search_count(ia, va, ib, vb):
    if len(ia) > len(ib):
        ia, va, ib, vb = ib, vb, ia, va
    s, lo, steps = 0.0, 0, 0
    for i, v in zip(ia, va):
        lo, st = _bisect_count(ib, i, lo); steps += st + 1
        if lo == len(ib):
            break
        if ib[lo] == i:
            s += v * vb[lo]
    return s, steps


def dot_gallop_count(ia, va, ib, vb):
    """小的那个的每个下标，在大的里先按 1、2、4… 往前跳，再在最后一段里二分。"""
    if len(ia) > len(ib):
        ia, va, ib, vb = ib, vb, ia, va
    s, lo, steps, n = 0.0, 0, 0, len(ib)
    for i, v in zip(ia, va):
        step, cur = 1, lo
        while cur < n and ib[cur] < i:
            steps += 1
            lo = cur + 1
            cur = lo + step - 1
            step *= 2
        steps += 1
        hi = min(cur + 1, n)
        lo, st = _bisect_count(ib[:hi], i, lo); steps += st
        if lo == n:
            break
        if lo < n and ib[lo] == i:
            s += v * vb[lo]
    return s, steps


def dot_hash_count(da, table):
    """da 是小向量的 (下标, 值) 列表，table 是大向量的哈希表；步数 = 探查次数。"""
    s, steps = 0.0, 0
    for i, v in da:
        w, p = table.get(i)
        steps += p
        s += v * w
    return s, steps


# ---------- 开放寻址（线性探查）哈希表 ----------

class OpenTable:
    """键是非负整数，值是浮点数。容量是 2 的幂，乘法哈希取高位，线性探查，装载因子超过 max_load 就翻倍。"""

    def __init__(self, cap=8, max_load=0.5, hash_kind="mult"):
        self.bits = max(3, (cap - 1).bit_length())
        self.cap = 1 << self.bits
        self.keys = [None] * self.cap
        self.vals = [0.0] * self.cap
        self.size = 0
        self.max_load = max_load
        self.hash_kind = hash_kind
        self.resizes = 0
        self.moved = 0

    def _h(self, k):
        if self.hash_kind == "mult":
            return ((k * GOLD) & MASK64) >> (64 - self.bits)
        return k & (self.cap - 1)                     # 恒等哈希取低位：结构化的键会扎堆

    def _slot(self, k):
        j, probes = self._h(k), 1
        while self.keys[j] is not None and self.keys[j] != k:
            j = (j + 1) & (self.cap - 1)
            probes += 1
        return j, probes

    def put(self, k, v):
        if (self.size + 1) > self.max_load * self.cap:
            self._grow()
        j, probes = self._slot(k)
        if self.keys[j] is None:
            self.size += 1
        self.keys[j], self.vals[j] = k, v
        return probes

    def get(self, k):
        j, probes = self._slot(k)
        return (self.vals[j] if self.keys[j] is not None else 0.0), probes

    def _grow(self):
        old = [(k, v) for k, v in zip(self.keys, self.vals) if k is not None]
        self.bits += 1
        self.cap = 1 << self.bits
        self.keys = [None] * self.cap
        self.vals = [0.0] * self.cap
        self.size = 0
        self.resizes += 1
        self.moved += len(old)
        for k, v in old:
            j, _ = self._slot(k)
            self.keys[j], self.vals[j] = k, v
            self.size += 1


class ChainTable:
    """链地址法：每个桶一个列表。"""

    def __init__(self, cap):
        self.cap = cap
        self.buckets = [[] for _ in range(cap)]

    def put(self, k, v):
        b = self.buckets[((k * GOLD) & MASK64) % self.cap]
        for t, (kk, _) in enumerate(b):
            if kk == k:
                b[t] = (k, v); return
        b.append((k, v))

    def get(self, k):
        b = self.buckets[((k * GOLD) & MASK64) % self.cap]
        for t, (kk, vv) in enumerate(b):
            if kk == k:
                return vv, t + 1
        return 0.0, len(b)


def probe_experiment(alpha, cap=1 << 14, rng=None, kind="linear"):
    """装满到装载因子 alpha，测成功和不成功查找的平均探查次数（键是随机的大整数）。"""
    rng = np.random.default_rng(0) if rng is None else rng
    n = int(alpha * cap)
    keys = rng.choice(1 << 40, size=2 * n, replace=False).tolist()
    ins, miss = keys[:n], keys[n:]
    if kind == "linear":
        t = OpenTable(cap=cap, max_load=1.0)
    else:
        t = ChainTable(cap)
    for k in ins:
        t.put(k, 1.0)
    succ = np.mean([t.get(k)[1] for k in ins])
    fail = np.mean([t.get(k)[1] for k in miss])
    return succ, fail


def knuth_linear(alpha):
    return 0.5 * (1 + 1 / (1 - alpha)), 0.5 * (1 + 1 / (1 - alpha) ** 2)


# ---------- 完美哈希（FKS 两层） ----------

P61 = (1 << 61) - 1                                   # 梅森素数，大于任何下标


def uhash(a, b, m):
    return lambda x: ((a * x + b) % P61) % m


def fks_build(keys, rng):
    """第一层：m = s 个桶，要求 Σ b_i² ≤ 4s；第二层：每个桶用 b_i² 个格子，重抽直到没有碰撞。"""
    s = len(keys)
    m = max(s, 1)
    tries1 = 0
    while True:
        tries1 += 1
        h = uhash(int(rng.integers(1, P61)), int(rng.integers(0, P61)), m)
        buckets = [[] for _ in range(m)]
        for k in keys:
            buckets[h(k)].append(k)
        if sum(len(b) ** 2 for b in buckets) <= 4 * s:
            break
    second, tries2 = [], []
    for b in buckets:
        if not b:
            second.append((None, [])); tries2.append(0); continue
        mb, t = len(b) ** 2, 0
        while True:
            t += 1
            g = uhash(int(rng.integers(1, P61)), int(rng.integers(0, P61)), mb)
            slots = [None] * mb
            ok = True
            for k in b:
                j = g(k)
                if slots[j] is not None:
                    ok = False; break
                slots[j] = k
            if ok:
                break
        second.append((g, slots)); tries2.append(t)
    space = sum(len(sl) for _, sl in second)
    return dict(h=h, second=second, tries1=tries1, tries2=tries2, space=space, m=m)


def fks_lookup(T, k):
    g, slots = T["second"][T["h"](k)]
    return g is not None and slots[g(k)] == k


# ---------- 生日问题 ----------

def p_collision_exact(k, m):
    if k > m:
        return 1.0
    return 1.0 - prod(1 - i / m for i in range(k))


def p_collision_exp(k, m):
    return 1.0 - exp(-k * (k - 1) / (2 * m))


def p_collision_lin(k, m):
    return k * (k - 1) / (2 * m)


def log_no_collision_exact(k, m):
    return sum(log(1 - i / m) for i in range(k)) if k <= m else float("-inf")


def simulate_collision(k, m, R, rng):
    hits = 0
    for _ in range(R):
        x = rng.integers(0, m, size=k)
        hits += len(np.unique(x)) < k
    return hits / R
