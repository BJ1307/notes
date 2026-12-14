"""第 68 题拓展：把 Vyukov 多生产者多消费者队列的"每格序号"一步步摆出来（单线程模拟）。

push 和 pop 各拆成两步："抢编号"（对共享计数器做 CAS）和"写完 / 读完后改格子的序号"。
把两步分开，才能摆出"一个写者抢到编号、还没写完就被暂停"这类交错。
"""


class Mpmc:
    def __init__(self, n):
        self.n = n
        self.seq = list(range(n))   # 格子 i 一开始等第 i 个写者
        self.data = ["·"] * n
        self.enq = 0                # 下一个写者要抢的编号
        self.deq = 0                # 下一个读者要抢的编号

    def claim_push(self):
        """返回抢到的编号；满了返回 None。"""
        pos = self.enq
        dif = self.seq[pos % self.n] - pos
        if dif == 0:
            self.enq = pos + 1      # 真实代码里这一步是 CAS
            return pos
        return None                 # dif < 0：上一圈的数据还没被读走

    def finish_push(self, pos, v):
        self.data[pos % self.n] = v
        self.seq[pos % self.n] = pos + 1

    def claim_pop(self):
        pos = self.deq
        dif = self.seq[pos % self.n] - (pos + 1)
        if dif == 0:
            self.deq = pos + 1
            return pos
        return None                 # dif < 0：第 pos 个数据还没写完

    def finish_pop(self, pos):
        v = self.data[pos % self.n]
        self.seq[pos % self.n] = pos + self.n
        return v


def trace():
    """容量 4。返回表格的行：[操作, enq, deq, seq, 格子内容, 说明]。"""
    q, rows = Mpmc(4), []

    def row(op, note):
        rows.append([op, q.enq, q.deq, " ".join(map(str, q.seq)), " ".join(q.data), note])

    row("开始", "格子 i 的序号是 i：等第 i 个写者")
    p0 = q.claim_push()
    row("写者 A 抢编号", f"格子 0 的序号 0 等于编号 {p0}：抢到 {p0}，enq 加一")
    p1 = q.claim_push()
    row("写者 B 抢编号", f"格子 1 的序号 1 等于编号 {p1}：抢到 {p1}")
    q.finish_push(p1, "b")
    row("写者 B 写完", f"格子 1 的序号改成 {p1} + 1 = {p1 + 1}：轮到第 {p1} 个读者")
    r = q.claim_pop()
    row("读者想取", f"格子 0 的序号 {q.seq[0]}，要等于 0 + 1 = 1 才能读；A 还没写完，读者看到“空”" if r is None else "")
    q.finish_push(p0, "a")
    row("写者 A 写完", "格子 0 的序号改成 1：轮到第 0 个读者")
    r0 = q.claim_pop()
    v0 = q.finish_pop(r0)
    row("读者取一个", f"读到 {v0}；格子 0 的序号改成 0 + 4 = 4：留给第 4 个写者")
    for k, v in zip(range(3), "cde"):
        q.finish_push(q.claim_push(), v)
    row("再写 3 个", "编号 2、3、4：第 4 个写者转了一圈，用格子 0（序号正好是 4）")
    full = q.claim_push()
    row("再写 1 个", f"编号 5 用格子 1，序号 {q.seq[1]} 小于 5：b 还没被读走，满了" if full is None else "")
    return rows


if __name__ == "__main__":
    for r in trace():
        print(r)
