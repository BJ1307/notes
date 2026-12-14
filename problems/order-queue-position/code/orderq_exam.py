import sys


class BIT:
    """树状数组，下标从 1 开始。"""

    def __init__(self, n):
        self.t = [0] * (n + 1)

    def add(self, i, d):                               # 第 i 个加 d
        while i < len(self.t):
            self.t[i] += d
            i += i & -i

    def sum(self, i):                                  # 前 i 个之和
        s = 0
        while i > 0:
            s += self.t[i]
            i -= i & -i
        return s


class OrderQueue:
    def __init__(self, max_puts):
        self.pos = {}                                  # id → 座位号（按 Put 的顺序 1, 2, 3, …，永不复用）
        self.qty = [0] * (max_puts + 1)                # 座位号 → 当前数量
        self.next = 0
        self.cnt, self.vol = BIT(max_puts), BIT(max_puts)

    def put(self, oid, q):
        self.next += 1
        i = self.pos[oid] = self.next
        self.qty[i] = q
        self.cnt.add(i, 1)
        self.vol.add(i, q)

    def delete(self, oid, q=-1):                       # q < 0 或 q ≥ 剩余：整笔删；否则部分撤单
        i = self.pos[oid]
        if q < 0 or q >= self.qty[i]:
            self.cnt.add(i, -1)
            self.vol.add(i, -self.qty[i])
            self.qty[i] = 0
            del self.pos[oid]
        else:
            self.vol.add(i, -q)
            self.qty[i] -= q

    def modify(self, oid, q):
        if q <= 0:
            return self.delete(oid)
        i = self.pos[oid]
        self.vol.add(i, q - self.qty[i])               # 改量不改位置：加上新旧之差
        self.qty[i] = q

    def query(self, oid):
        i = self.pos[oid]
        return self.cnt.sum(i - 1), self.vol.sum(i - 1)   # 排在它前面的笔数、数量


if __name__ == "__main__":                             # 测试用：maxPuts，然后每行 PUT id q / DEL id q / MOD id q / QRY id
    tok = sys.stdin.read().split()
    book, k = OrderQueue(int(tok[0])), 1
    while k < len(tok):
        op, oid = tok[k], tok[k + 1]
        if op == "QRY":
            print(*book.query(oid))
            k += 2
            continue
        q = int(tok[k + 2])
        k += 3
        if op == "PUT":
            book.put(oid, q)
        elif op == "DEL":
            book.delete(oid, q)
        else:
            book.modify(oid, q)
