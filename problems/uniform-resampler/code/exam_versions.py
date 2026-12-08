"""考场上的两个版本。

ExamResampler     ：先写出来的最简版，6 行。每次 min(self.cnt) 扫一遍 k 个格子，每个样本 O(k)。
CompactResampler  ：面试官追问"能不能更快"时改成的版本，把 _increment 并进 offer，摊还 O(1)。

两个版本都接受 rng 参数，只是为了测试时让它们用同一串随机数逐个比对决定；
考场上直接用 random.random() 即可。
"""
import random


class ExamResampler:
    def __init__(self, lo, hi, k, rng=random):
        self.lo, self.k = lo, k
        self.w = (hi - lo) / k              # 每个格子的宽度 h
        self.cnt = [0] * k                  # n_j，k 个计数器，这就是全部内存
        self.rng = rng

    def offer(self, x):
        j = min(int((x - self.lo) / self.w), self.k - 1)       # 第几格；x == hi 时放进最后一格
        self.cnt[j] += 1                                         # 先学习
        return self.rng.random() < min(self.cnt) / self.cnt[j]   # 再决定：以 n_min / n_j 留下


class CompactResampler:
    def __init__(self, lo, hi, k, rng=random):
        self.lo, self.k, self.w = lo, k, (hi - lo) / k
        self.cnt = [0] * k
        self.mn, self.at_mn = 0, k          # 当前最小计数；有几格等于它
        self.rng = rng

    def offer(self, x):
        j = min(max(int((x - self.lo) / self.w), 0), self.k - 1)
        c = self.cnt[j]; self.cnt[j] = c + 1
        if c == self.mn:
            self.at_mn -= 1
            if self.at_mn == 0:             # 最后一个停在最小值上的格子也离开了
                self.mn += 1
                self.at_mn = self.cnt.count(self.mn)
        return self.rng.random() < self.mn / self.cnt[j]
