"""维护最大值、最小值的几种情况（工程页第 2 问）。C++ 对照版本见 maxmin.cpp。

MinTracker   计数只加 1 时维护最小值：记最小值和"有几格停在最小值上"
MaxTracker   计数只减 1 时维护最大值：MinTracker 的镜像
LevelTracker 加 1、减 1 都有：level[h] 是停在高度 h 的格子数，最值严格 O(1)
window_max   滑动窗口最大值：单调递减队列，摊还 O(1)
"""
from collections import deque


class MinTracker:
    def __init__(self, counts):
        self.counts = list(counts)
        self.mn = min(self.counts)
        self.n_at = self.counts.count(self.mn)
        self.work = 0                              # 重扫一共看了多少个格子（只为统计开销）

    def inc(self, j):
        old = self.counts[j]
        self.counts[j] = old + 1
        if old == self.mn:                         # 这一格原来停在地面上
            self.n_at -= 1
            if self.n_at == 0:                     # 最后一个也离开了：地面上升 1
                self.mn += 1
                self.n_at = self.counts.count(self.mn)
                self.work += len(self.counts)


class MaxTracker:
    def __init__(self, counts):
        self.counts = list(counts)
        self.mx = max(self.counts)
        self.n_at = self.counts.count(self.mx)

    def dec(self, j):
        old = self.counts[j]
        self.counts[j] = old - 1
        if old == self.mx:                         # 这一格原来停在天花板上
            self.n_at -= 1
            if self.n_at == 0:                     # 最后一个也离开了：天花板下降 1
                self.mx -= 1
                self.n_at = self.counts.count(self.mx)


class LevelTracker:
    def __init__(self, counts):
        self.counts = list(counts)
        self.level = {}                            # 高度 -> 停在这个高度的格子数
        for c in self.counts:
            self.level[c] = self.level.get(c, 0) + 1
        self.mx, self.mn = max(self.counts), min(self.counts)

    def move(self, j, d):                          # d 是 +1 或 -1
        old = self.counts[j]
        new = old + d
        self.counts[j] = new
        self.level[old] -= 1
        if self.level[old] == 0:
            del self.level[old]                    # 这一层空了
        self.level[new] = self.level.get(new, 0) + 1
        if new > self.mx:                          # 冲破天花板
            self.mx = new
        elif old == self.mx and old not in self.level:
            self.mx = new                          # 从天花板离开，且那层空了
        if new < self.mn:
            self.mn = new
        elif old == self.mn and old not in self.level:
            self.mn = new


def window_max(xs, W):
    dq, out = deque(), []                          # dq 存下标；对应的值从队头到队尾递减
    for i, x in enumerate(xs):
        while dq and xs[dq[-1]] <= x:              # 队尾不比新数大：永远当不了最大值
            dq.pop()
        dq.append(i)
        if dq[0] <= i - W:                         # 队头滑出窗口
            dq.popleft()
        if i >= W - 1:
            out.append(xs[dq[0]])
    return out
