"""考场版：LeetCode 1381 带增量操作的栈，三个操作都是 O(1)。

输入（标准输入）：第一个数是 maxSize；之后每个操作：push x、pop、inc k val。每次 pop 输出一行结果。
"""
import sys


class CustomStack:
    def __init__(self, maxSize):
        self.cap = maxSize
        self.st = []                    # 原始值
        self.inc = []                   # 便利贴：inc[i] 表示位置 0..i 都还要加这么多

    def push(self, x):
        if len(self.st) < self.cap:     # 满了就忽略
            self.st.append(x)
            self.inc.append(0)          # 新元素没有欠账

    def pop(self):
        if not self.st:
            return -1
        i = len(self.st) - 1            # 栈顶的位置
        if i > 0:
            self.inc[i - 1] += self.inc[i]          # 欠账往下传
        return self.st.pop() + self.inc.pop()       # 原始值 + 自己身上的便利贴

    def increment(self, k, val):
        i = min(k, len(self.st)) - 1    # 受影响的最高位置
        if i >= 0:
            self.inc[i] += val          # 只在这一个位置记一笔


def main():
    tok = sys.stdin.read().split()
    s = CustomStack(int(tok[0]))
    out, p = [], 1
    while p < len(tok):
        if tok[p] == "push":
            s.push(int(tok[p + 1]))
            p += 2
        elif tok[p] == "pop":
            out.append(s.pop())
            p += 1
        else:                           # inc k val
            s.increment(int(tok[p + 1]), int(tok[p + 2]))
            p += 3
    print("\n".join(map(str, out)))


if __name__ == "__main__":
    main()
