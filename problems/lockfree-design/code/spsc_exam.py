"""第 68 题考场版（Python）：SPSC 环形队列的下标算术。

Python 没有内存顺序可控，CPython 的 GIL 也让两个线程不能真正同时跑，
所以这里只演示"两个只增不减的计数器 + 按位与取模"的逻辑；真正的多线程版本见 spsc_exam.cpp。
"""


class SpscQueue:
    def __init__(self, n):
        assert n > 0 and n & (n - 1) == 0       # 容量必须是 2 的幂
        self.n = n
        self.buf = [None] * n
        self.head = 0                           # 下一个要读的位置：只有消费者改
        self.tail = 0                           # 下一个要写的位置：只有生产者改

    def push(self, v):
        if self.tail - self.head == self.n:
            return False                        # 满
        self.buf[self.tail & (self.n - 1)] = v  # 先写数据
        self.tail += 1                          # 再发布
        return True

    def pop(self):
        if self.head == self.tail:
            return None                         # 空
        v = self.buf[self.head & (self.n - 1)]  # 先读数据
        self.head += 1                          # 再告诉生产者这个格子可以覆盖了
        return v


def demo():
    q = SpscQueue(8)
    for i in range(5):
        q.push(i)
    for _ in range(3):
        q.pop()
    pushed = sum(q.push(i) for i in range(5, 12))
    got = []
    while (v := q.pop()) is not None:
        got.append(v)
    return pushed, got


if __name__ == "__main__":
    pushed, got = demo()
    print(f"放 5 个、取 3 个之后再放 7 个：成功 {pushed} 个（容量 8，满了）")
    print(f"全部取出 {len(got)} 个：" + "".join(f"{x} " for x in got))
