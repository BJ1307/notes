"""第 67 题：内存池的原理，用 Python 的数组下标来模拟（Python 不能直接管理内存，但链表的逻辑完全一样）。

一块容量为 capacity 的"内存"被切成同样大小的格子，格子编号 0 … capacity−1。
空着的格子用空闲链表串起来：next[i] 是"格子 i 后面的空格子"，head 是链表头，−1 表示链表空了。
分配：取 head；释放：把格子挂回 head。都是 O(1)，不需要搜索。
debug=True 时多记一个状态数组，用来抓"重复释放"和"释放没分配过的格子"这两种最常见的错误。
"""


class IndexPool:
    def __init__(self, capacity, debug=True, grow=True):
        self.next = list(range(1, capacity)) + [-1]   # 一开始所有格子都空：0 → 1 → 2 → … → −1
        self.head = 0 if capacity > 0 else -1
        self.used = [False] * capacity
        self.debug, self.grow = debug, grow
        self.live = 0

    def _grow(self):
        """池子满了：容量翻倍，新格子串成一条链挂到空闲链表上（C++ 版是再向系统要一整块）。"""
        old = len(self.next)
        new = max(1, old)
        self.next += list(range(old + 1, old + new)) + [-1]
        self.used += [False] * new
        self.head = old

    def alloc(self):
        if self.head == -1:
            if not self.grow:
                raise MemoryError("池子满了")
            self._grow()
        i = self.head
        self.head = self.next[i]                       # 链表头往后挪一格
        if self.debug:
            self.used[i] = True
        self.live += 1
        return i

    def free(self, i):
        if self.debug and not self.used[i]:
            raise RuntimeError(f"格子 {i} 没有被分配，不能释放（重复释放？）")
        self.next[i] = self.head                       # 挂回链表头
        self.head = i
        if self.debug:
            self.used[i] = False
        self.live -= 1

    def free_list(self):
        """从头沿着链表走一遍，返回所有空格子（演示用，O(空格子数)）。"""
        out, i = [], self.head
        while i != -1:
            out.append(i)
            i = self.next[i]
        return out


def random_trace(n, capacity, seed):
    """随机地分配和释放，检查：同一个格子不会同时给两个人；活着的 + 空着的 = 容量。"""
    import random
    rng = random.Random(seed)
    p = IndexPool(capacity)
    owner = {}
    for k in range(n):
        if not owner or rng.random() < 0.55:
            i = p.alloc()
            assert i not in owner
            owner[i] = k
        else:
            i = rng.choice(list(owner))
            p.free(i)
            del owner[i]
        assert len(owner) + len(p.free_list()) == len(p.next)
    return p


if __name__ == "__main__":
    p = IndexPool(4)
    a, b, c = p.alloc(), p.alloc(), p.alloc()
    print("分配 a b c:", a, b, c, " 空闲链表:", p.free_list())
    p.free(b)
    print("释放 b 后空闲链表:", p.free_list())
    print("再分配得到:", p.alloc())
    try:
        p.free(b); p.free(b)
    except RuntimeError as e:
        print("抓到错误:", e)
