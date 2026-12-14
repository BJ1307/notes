"""考场版 bot：门槛表（经验分布）+ 相关性开关。"""
import numpy as np

STATES = [s for s in range(512)]          # 最近 9 人是否成交，最低位是上一个人


def ok(s):                                # 接受当前这个人是否合法
    return bin(s & 3).count("1") <= 1 and bin(s).count("1") <= 4


class Bot:
    def __init__(self, n):
        self.n, self.t, self.s, self.seen, self.c, self.mode = n, 0, 0, [], None, "iid"

    def thresholds(self, horizon):        # c[k][s]：还剩 k+1 人、状态 s 时的门槛
        x = np.sort(self.seen); m = len(x)
        tail = np.r_[np.cumsum(x[::-1])[::-1], 0.0]
        s = np.arange(512); s0 = (s << 1) & 511; s1 = s0 | 1
        good = np.array([ok(v) for v in s])
        V, c = np.zeros(512), []
        for _ in range(horizon):
            cost = V[s0] - V[s1]                               # 占用一个名额的机会成本
            i = np.searchsorted(x, cost, side="right")
            gain = (tail[i] - cost * (m - i)) / m              # E[(X - cost)^+]
            c.append(np.where(good, cost, np.inf))
            V = V[s0] + np.where(good, gain, 0.0)
        return c

    def decide(self, price):
        self.seen.append(price); self.t += 1
        if not ok(self.s):
            a = False
        elif self.t <= 8:                                       # 刚开始：高于已见中位数就卖
            a = price >= np.median(self.seen)
        else:
            if self.c is None or self.t in (16, 32, 64, 128, 256, 512, 1024, 2048):
                lp = np.log(self.seen)
                r = np.corrcoef(lp[:-1], lp[1:])[0, 1]
                self.mode = "fill" if r > 0.7 else "iid"         # 强相关：能卖就卖
                self.c = self.thresholds(min(self.n - self.t + 1, 300))
            k = min(self.n - self.t, len(self.c) - 1)
            a = True if self.mode == "fill" else price >= self.c[k][self.s]
        self.s = ((self.s << 1) | int(a)) & 511
        return a
