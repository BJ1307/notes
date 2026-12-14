class Pool:
    """用数组下标代替指针的固定大小内存池：next[i] 就是格子 i 里那张“下一个空格子”的纸条。"""

    def __init__(self, n):
        self.slots = [None] * n                          # 格子里放的对象
        self.next = list(range(1, n)) + [-1]            # 空闲链表 0 → 1 → … → n−1，−1 表示结束
        self.head = 0 if n > 0 else -1

    def alloc(self, obj):
        if self.head == -1:                              # 满了：容量翻倍，新格子串成一条链
            old = len(self.slots)
            add = max(old, 1)
            self.slots += [None] * add
            self.next += list(range(old + 1, old + add)) + [-1]
            self.head = old
        i = self.head
        self.head = self.next[i]                         # 取链表头，头后移一格
        self.slots[i] = obj
        return i

    def free(self, i):
        self.slots[i] = None
        self.next[i] = self.head                         # 挂回链表头：后进先出
        self.head = i


if __name__ == "__main__":
    p = Pool(4)
    a, b, c = p.alloc("a"), p.alloc("b"), p.alloc("c")
    p.free(b)
    d = p.alloc("d")
    e, f = p.alloc("e"), p.alloc("f")
    print("a b c 拿到的格子:", a, b, c)
    print("释放 b 后再分配，d 用的正是 b 的格子:", d == b)
    print("e 是最后一个原有格子:", e == 3, "；f 来自扩容后的新格子:", f >= 4, "；容量:", len(p.slots))
