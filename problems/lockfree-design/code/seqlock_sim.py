"""第 68 题拓展 2：把 seqlock 的一次"读到一半被改"一步步摆出来（单线程模拟两个线程的交错）。

写者：序号加一（奇数：正在写）→ 写数据 → 序号再加一（偶数：写完了）。
读者：读序号 s1（奇数就重来）→ 读数据 → 读序号 s2；s1 == s2 才算成功。
"""


class SeqLock:
    def __init__(self, bid, ask):
        self.seq = 0
        self.bid, self.ask = bid, ask


def trace():
    s, rows = SeqLock(100, 101), []
    hand = {}

    def row(who, what):
        held = "，".join(f"{k} {v}" for k, v in hand.items()) or "无"
        rows.append([len(rows) + 1, who, what, s.seq, f"{s.bid} / {s.ask}", held])

    hand["s1"] = s.seq
    row("读者", f"读序号 s1 = {hand['s1']}，偶数，开始读")
    hand["买一"] = s.bid
    row("读者", "读买一")
    s.seq += 1
    row("写者", "序号加一，变成奇数：正在写")
    s.bid = 101
    row("写者", "写买一")
    s.ask = 102
    row("写者", "写卖一")
    s.seq += 1
    row("写者", "序号再加一，变成偶数：写完了")
    hand["卖一"] = s.ask
    row("读者", "读卖一")
    s2 = s.seq
    row("读者", f"读序号 s2 = {s2}，不等于 s1 = {hand['s1']}：读的时候被改过，丢掉重读")
    hand = {"s1": s.seq}
    row("读者", f"重读：s1 = {hand['s1']}，偶数")
    hand["买一"], hand["卖一"] = s.bid, s.ask
    row("读者", "读买一、卖一")
    s2 = s.seq
    row("读者", f"读序号 s2 = {s2}，等于 s1：成功")
    return rows


if __name__ == "__main__":
    for r in trace():
        print(r)
