"""第 66 题：订单队列的四个操作，都不能是 O(n)。

  Put(id, qty)        把订单排到队尾
  Delete(id[, qty])   删掉订单；给了 qty 且小于剩余数量时只减掉这么多（部分撤单），否则整笔删除
  Modify(id, qty)     把订单的数量改成 qty（排队位置不变）
  Query(id)           排在它前面、还活着的订单有几笔，数量加起来是多少

做法：每笔订单按到达顺序拿一个"座位号" 1, 2, 3, …（永不复用）。两棵树状数组（Fenwick 树）分别记录每个座位
"有没有活着的订单"（0/1）和"数量"；哈希表记录 id → 座位号。前缀和就是"前面有几笔、多少量"，O(log n)。
"""


class Fenwick:
    """树状数组：tree[i] 存 a[i − lowbit(i) + 1 .. i] 的和，lowbit(i) = i & (−i)。下标从 1 开始。"""

    def __init__(self):
        self.tree = [0]                       # tree[0] 不用

    def prefix(self, i):
        """a[1] + … + a[i]：每次去掉最低位的 1，最多 log₂ i 步。"""
        s = 0
        while i > 0:
            s += self.tree[i]
            i -= i & -i
        return s

    def add(self, i, delta):
        """a[i] += delta：所有覆盖 i 的节点都要加，每次加上最低位的 1。"""
        n = len(self.tree) - 1
        while i <= n:
            self.tree[i] += delta
            i += i & -i

    def append(self, value):
        """在末尾加一个新元素 a[n+1] = value，O(log n)，不用重建：
        tree[i] 覆盖 (i − lowbit(i), i]，它等于 value 加上 a[i − lowbit(i) + 1 .. i − 1] 的和，
        而后者 = prefix(i − 1) − prefix(i − lowbit(i))，两个前缀和都只用到已有的节点。"""
        i = len(self.tree)
        self.tree.append(value + self.prefix(i - 1) - self.prefix(i - (i & -i)))


class OrderQueue:
    def __init__(self):
        self.slot = {}                        # id → 座位号
        self.qty = []                         # 座位号 − 1 → 当前数量（删除后为 0）
        self.cnt_tree = Fenwick()             # 每个座位：活着记 1，删了记 0
        self.qty_tree = Fenwick()             # 每个座位的数量

    def put(self, oid, q):
        if oid in self.slot:
            raise KeyError(f"{oid} 已经存在")
        self.qty.append(q)
        self.cnt_tree.append(1)
        self.qty_tree.append(q)
        self.slot[oid] = len(self.qty)        # 新座位号 = 目前的总座位数

    def delete(self, oid, q=None):
        i = self.slot[oid]
        cur = self.qty[i - 1]
        if q is None or q >= cur:             # 整笔删除
            self.qty_tree.add(i, -cur)
            self.cnt_tree.add(i, -1)
            self.qty[i - 1] = 0
            del self.slot[oid]
        else:                                 # 部分撤单：只减数量，位置不变
            self.qty_tree.add(i, -q)
            self.qty[i - 1] = cur - q

    def modify(self, oid, q):
        if q <= 0:
            return self.delete(oid)
        i = self.slot[oid]
        self.qty_tree.add(i, q - self.qty[i - 1])
        self.qty[i - 1] = q

    def query(self, oid):
        i = self.slot[oid]
        return self.cnt_tree.prefix(i - 1), self.qty_tree.prefix(i - 1)


class NaiveQueue:
    """对照用的 O(n) 版本：一个按顺序排的 list，查询时从头数。"""

    def __init__(self):
        self.items = []                       # [id, qty]，删除时直接从 list 里移除（O(n)）

    def _find(self, oid):
        for k, (i, _) in enumerate(self.items):
            if i == oid:
                return k
        raise KeyError(oid)

    def put(self, oid, q):
        self.items.append([oid, q])

    def delete(self, oid, q=None):
        k = self._find(oid)
        if q is None or q >= self.items[k][1]:
            self.items.pop(k)
        else:
            self.items[k][1] -= q

    def modify(self, oid, q):
        if q <= 0:
            return self.delete(oid)
        self.items[self._find(oid)][1] = q

    def query(self, oid):
        k = self._find(oid)
        return k, sum(q for _, q in self.items[:k])


def random_ops(n, seed, id_len=8):
    """随机生成一串合法的操作：大约一半 Put，其余在活着的订单上 Delete（整笔或部分）/ Modify / Query。
    id 是随机字符串（保证不重复）。生成时自己记着每笔订单的数量，所以生成的每个操作都合法。"""
    import random
    rng = random.Random(seed)
    alive, used, ops = {}, set(), []          # alive：id → 当前数量
    letters = "abcdefghijklmnopqrstuvwxyz0123456789"
    for _ in range(n):
        r = rng.random()
        if not alive or r < 0.45:
            oid = "".join(rng.choice(letters) for _ in range(id_len))
            while oid in used:
                oid = "".join(rng.choice(letters) for _ in range(id_len))
            used.add(oid)
            alive[oid] = rng.randint(1, 100)
            ops.append(("PUT", oid, alive[oid]))
            continue
        oid = rng.choice(list(alive))
        if r < 0.6:
            x = None if rng.random() < 0.5 else rng.randint(1, 30)
            ops.append(("DEL", oid, x))
            if x is None or x >= alive[oid]:
                del alive[oid]
            else:
                alive[oid] -= x
        elif r < 0.75:
            alive[oid] = rng.randint(1, 100)
            ops.append(("MOD", oid, alive[oid]))
        else:
            ops.append(("QRY", oid, None))
    return ops


def run_ops(q, ops):
    """依次执行，返回所有查询结果。"""
    out = []
    for op, oid, x in ops:
        if op == "PUT":
            q.put(oid, x)
        elif op == "DEL":
            q.delete(oid, x)
        elif op == "MOD":
            q.modify(oid, x)
        else:
            out.append(q.query(oid))
    return out


if __name__ == "__main__":
    q = OrderQueue()
    for i, n in [("1", 1), ("2", 2), ("3", 3), ("4", 4)]:
        q.put(i, n)
    q.delete("2")
    q.modify("3", 1)
    print("Query(4) =", q.query("4"))       # (2, 2)
