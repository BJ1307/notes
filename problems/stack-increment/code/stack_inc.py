"""第 69 题：LeetCode 1381 带增量操作的栈，要求每个操作都不是 O(n)。

CustomStack(maxSize)、push(x)（满了就忽略）、pop()（空了返回 −1）、increment(k, val)（栈底的 k 个元素都加 val）。
直接做 increment 要改 k 个数，是 O(k)。懒标记：inc[i] 记"从栈底到第 i 个元素都还欠着加 inc[i]"，
increment 只在第 min(k, size) − 1 个位置记一笔；pop 时把欠账加到弹出的元素上，并把欠账往下传给下一个元素。
"""


class CustomStack:
    def __init__(self, max_size):
        self.cap = max_size
        self.st = []                  # 元素的原始值
        self.inc = []                 # inc[i]：位置 0..i 都还要加的量（只在 i 处记一笔）

    def push(self, x):
        if len(self.st) < self.cap:
            self.st.append(x)
            self.inc.append(0)

    def pop(self):
        if not self.st:
            return -1
        i = len(self.st) - 1
        if i > 0:
            self.inc[i - 1] += self.inc[i]        # 欠账往下传：位置 0..i−1 也欠着这笔
        return self.st.pop() + self.inc.pop()

    def increment(self, k, val):
        i = min(k, len(self.st)) - 1
        if i >= 0:
            self.inc[i] += val                     # O(1)：只在最高的受影响位置记一笔

    def peek_all(self):
        """调试用：算出每个位置的真实值（从栈顶往下累加欠账），O(n)。"""
        out, carry = [0] * len(self.st), 0
        for i in range(len(self.st) - 1, -1, -1):
            carry += self.inc[i]
            out[i] = self.st[i] + carry
        return out


class NaiveStack:
    def __init__(self, max_size):
        self.cap, self.st = max_size, []

    def push(self, x):
        if len(self.st) < self.cap:
            self.st.append(x)

    def pop(self):
        return self.st.pop() if self.st else -1

    def increment(self, k, val):
        for i in range(min(k, len(self.st))):      # O(k)
            self.st[i] += val


def random_ops(n, cap, seed):
    import random
    rng = random.Random(seed)
    ops = []
    for _ in range(n):
        r = rng.random()
        if r < 0.4:
            ops.append(("push", rng.randint(1, 100)))
        elif r < 0.7:
            ops.append(("pop",))
        else:
            ops.append(("increment", rng.randint(1, cap + 2), rng.randint(1, 100)))
    return ops


def run(s, ops):
    out = []
    for op in ops:
        if op[0] == "push":
            s.push(op[1])
        elif op[0] == "pop":
            out.append(s.pop())
        else:
            s.increment(op[1], op[2])
    return out


if __name__ == "__main__":
    # LeetCode 的例子
    s = CustomStack(3)
    res = [None]
    for op in [("push", 1), ("push", 2), ("pop",), ("push", 2), ("push", 3), ("push", 4),
               ("increment", 5, 100), ("increment", 2, 100), ("pop",), ("pop",), ("pop",), ("pop",)]:
        r = run(s, [op])                         # 每个操作都要执行；只有 pop 有返回值
        res.append(r[0] if r else None)
    print(res)   # [None, None, None, 2, None, None, None, None, None, 103, 202, 201, -1]
