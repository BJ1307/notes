"""第 69 题的辅助代码：朴素版本、随机操作、对拍，以及两个拓展。

- NaiveStack：increment 逐个加，O(k)，用来对拍。
- peek_all：从栈顶往下累加便利贴，算出每个位置的真实值（调试用，O(n)）。
- TopIncStack：拓展 1，"栈顶 k 个加 val"，也是 O(1)。
- PeekStack：拓展 2，随时读第 j 个元素的真实值，用树状数组，每个操作 O(log n)。
"""
import random

from stackinc_exam import CustomStack


class NaiveStack:
    def __init__(self, max_size):
        self.cap, self.st = max_size, []

    def push(self, x):
        if len(self.st) < self.cap:
            self.st.append(x)

    def pop(self):
        return self.st.pop() if self.st else -1

    def increment(self, k, val):                # 栈底 k 个，逐个加，O(k)
        for i in range(min(k, len(self.st))):
            self.st[i] += val

    def increment_top(self, k, val):            # 栈顶 k 个，逐个加，O(k)
        for i in range(len(self.st) - min(k, len(self.st)), len(self.st)):
            self.st[i] += val

    def get(self, j):
        return self.st[j]


def peek_all(s):
    """CustomStack 每个位置的真实值：从栈顶往下累加便利贴。"""
    out, carry = [0] * len(s.st), 0
    for i in range(len(s.st) - 1, -1, -1):
        carry += s.inc[i]
        out[i] = s.st[i] + carry
    return out


def random_ops(n, cap, seed, top=False, peek=False):
    rng = random.Random(seed)
    ops = []
    for _ in range(n):
        r = rng.random()
        if r < 0.4:
            ops.append(("push", rng.randint(1, 100)))
        elif r < 0.65:
            ops.append(("pop",))
        elif peek and r < 0.8:
            ops.append(("get", rng.randint(0, cap - 1)))
        else:
            ops.append(("increment_top" if top else "increment", rng.randint(1, cap + 2), rng.randint(1, 100)))
    return ops


def run(s, ops):
    """依次执行操作，返回所有有返回值的操作（pop、get）的结果。get 越界时记 None。"""
    out = []
    for op in ops:
        if op[0] == "push":
            s.push(op[1])
        elif op[0] == "pop":
            out.append(s.pop())
        elif op[0] == "get":
            out.append(s.get(op[1]) if op[1] < len(s.st) else None)
        else:
            getattr(s, op[0])(op[1], op[2])
    return out


class TopIncStack:
    """拓展 1：栈顶 k 个加 val。真实值 real[j] = st[j] + (d[0] + … + d[j])，T 是当前所有 d 的和。"""

    def __init__(self, max_size):
        self.cap, self.st, self.d, self.T = max_size, [], [], 0

    def push(self, x):
        if len(self.st) < self.cap:
            self.st.append(x - self.T)          # 新元素的前缀和正好是 T，存 x − T，真实值就是 x
            self.d.append(0)

    def pop(self):
        if not self.st:
            return -1
        v = self.st.pop() + self.T              # 栈顶的前缀和就是 T
        self.T -= self.d.pop()                  # 下一个栈顶的前缀和少了 d[栈顶]
        return v

    def increment_top(self, k, val):
        m = min(k, len(self.st))
        if m > 0:
            self.d[len(self.st) - m] += val     # 从位置 size − m 起往上都加 val
            self.T += val


class Fenwick:
    """树状数组：单点加、前缀和，都是 O(log n)。下标从 0 开始。"""

    def __init__(self, n):
        self.t = [0] * (n + 1)

    def add(self, i, v):
        i += 1
        while i < len(self.t):
            self.t[i] += v
            i += i & -i

    def prefix(self, i):                        # 位置 0..i 的和；i = −1 时是 0
        i += 1
        s = 0
        while i > 0:
            s += self.t[i]
            i -= i & -i
        return s


class PeekStack(CustomStack):
    """拓展 2：在考场版上加一个树状数组，和 inc 同步，随时可以读第 j 个元素的真实值。"""

    def __init__(self, max_size):
        super().__init__(max_size)
        self.fw = Fenwick(max_size)

    def pop(self):
        if not self.st:
            return -1
        i = len(self.st) - 1
        a = self.inc[i]
        if i > 0:
            self.fw.add(i - 1, a)               # 和 inc[i − 1] += inc[i] 同步
        self.fw.add(i, -a)                      # 位置 i 清零，下次 push 到这里时从 0 开始
        return super().pop()

    def increment(self, k, val):
        i = min(k, len(self.st)) - 1
        if i >= 0:
            self.fw.add(i, val)
        super().increment(k, val)

    def get(self, j):
        """真实值 = 原始值 + 从 j 到栈顶的便利贴之和。"""
        top = len(self.st) - 1
        return self.st[j] + self.fw.prefix(top) - self.fw.prefix(j - 1)
