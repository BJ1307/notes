"""第 68 题：把两个线程的执行顺序一步步摆出来，重现无锁栈的 ABA 问题，再看版本号怎么修好它。

栈用下标表示：top 是栈顶节点（None 表示空），nxt[x] 是 x 下面的节点。
CAS(期望值, 新值)：只有当 top 仍然等于"期望值"时才把它改成"新值"，否则失败——这是 CPU 提供的原子指令。
带版本号时，top 是 (节点, 版本号)，每次修改版本号加一。
"""


class Stack:
    def __init__(self, items, tagged):
        self.nxt = {}
        self.tagged = tagged
        self.top = (None, 0) if tagged else None
        for x in reversed(items):                 # items[0] 在栈顶
            self.push(x)

    def node(self, t):
        return t[0] if self.tagged else t

    def cas(self, expect, new):
        if self.top == expect:
            self.top = new
            return True
        return False

    def make(self, old, x):
        return (x, old[1] + 1) if self.tagged else x

    def push(self, x):
        old = self.top
        self.nxt[x] = self.node(old)
        assert self.cas(old, self.make(old, x))  # 单线程时一定成功

    def pop(self):
        old = self.top
        x = self.node(old)
        assert self.cas(old, self.make(old, self.nxt[x]))
        return x

    def as_list(self, limit=10):
        out, x = [], self.node(self.top)
        while x is not None and len(out) < limit:
            out.append(x)
            x = self.nxt[x]
        return out


def aba_scenario(tagged):
    """栈：A → B → C。
    线程 1 开始弹出：读到 top = A、A 的下一个是 B，准备 CAS(A → B)，然后被操作系统暂停。
    线程 2：弹出 A，弹出 B（B 被拿去用了），再把 A 压回去。现在栈是 A → C，栈顶又是 A。
    线程 1 恢复，执行 CAS(期望 A, 改成 B)。"""
    s = Stack(["A", "B", "C"], tagged)
    log = [f"初始：栈 {s.as_list()}，top = {s.top}"]
    t1_old = s.top                               # 线程 1 读到的栈顶
    t1_next = s.nxt[s.node(t1_old)]              # 线程 1 读到的"下一个"
    log.append(f"线程 1：读到 top = {t1_old}，下一个 = {t1_next}，然后被暂停")
    a = s.pop(); b = s.pop()
    log.append(f"线程 2：弹出 {a}、弹出 {b}（{b} 正在被线程 2 使用）")
    s.push(a)
    log.append(f"线程 2：把 {a} 压回去，栈 {s.as_list()}，top = {s.top}")
    ok = s.cas(t1_old, s.make(t1_old, t1_next))
    log.append(f"线程 1：CAS(期望 {t1_old} → 改成 {s.make(t1_old, t1_next)}) {'成功' if ok else '失败，重新读栈顶再试'}")
    if not ok:                                   # 带版本号：失败后按正常流程重试
        x = s.pop()
        log.append(f"线程 1：重试，弹出 {x}，栈 {s.as_list()}")
    else:
        x = s.node(t1_old)
        log.append(f"线程 1：以为弹出了 {x}，现在栈 {s.as_list()}——{b} 正被线程 2 使用，却又出现在栈里")
    corrupted = b in s.as_list()
    return log, corrupted


if __name__ == "__main__":
    for tagged in (False, True):
        print("== 带版本号" if tagged else "== 不带版本号")
        log, bad = aba_scenario(tagged)
        print("\n".join(log))
        print("结果：", "栈被破坏" if bad else "正确")
