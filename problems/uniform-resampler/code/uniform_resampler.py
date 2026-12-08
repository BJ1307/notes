"""
UniformResampler：数据一个一个到来，对每个样本决定"留"或"丢"，
让留下来的样本越来越接近 [lo, hi] 上的均匀分布。

原理：留下的密度 ∝ f(x) * p(x)，要它处处相等就取 p = min f / f。
f 未知，用 k 个等宽格子的计数估计，于是落在第 j 格时 p_j = n_min / n_j。
内存：k 个计数 + 两个整数，O(k)。时间：每个样本摊还 O(1)。

本文件包含：
- UniformResampler   主解法（概率版）
- BalancedResampler  追问变体：各格留下的数量最多相差 slack，但样本不独立
- AdaptiveResampler  追问变体：多层直方图，分辨率随 N 变细
- sample_skewed      讲义里一直用的测试分布 f(x) = (1 + 3x) / 2.5
"""
import math
import random


class UniformResampler:
    def __init__(self, lo, hi, k, seed=None):
        if not hi > lo or k < 1:
            raise ValueError("需要 hi > lo 且 k >= 1")
        self.lo, self.k = lo, k
        self.width = (hi - lo) / k          # 每个格子的宽度 h
        self.counts = [0] * k               # counts[j]：第 j 格一共来过多少个样本（n_j）
        self.min_count = 0                  # 当前最小计数 n_min
        self.n_at_min = k                   # 有几个格子的计数正好等于 n_min
        self.rng = random.Random(seed)      # 私有随机数发生器；给定 seed 结果可复现
        self.rescans = 0                    # 重扫了几次（只为讲解时统计开销）

    def _bin(self, x):
        """x 落在第几格（0 到 k-1）。"""
        j = int((x - self.lo) / self.width)
        return min(max(j, 0), self.k - 1)   # 小于 lo 的归第 0 格，x == hi 归最后一格

    def _increment(self, j):
        """第 j 格计数加 1，同时维护最小值和"停在最小值上的格子数"。"""
        old = self.counts[j]
        self.counts[j] = old + 1
        if old == self.min_count:           # 这一格原来停在最小值上
            self.n_at_min -= 1              # 停在最小值上的格子少了一个
            if self.n_at_min == 0:          # 最后一个也离开了：最小值整体上升 1
                self.min_count += 1
                # 重新数一遍有几格等于新最小值。花 O(k)，但一共只发生 n_min 次，
                # 而 k * n_min <= N，所以摊到每个样本是 O(1)。
                self.n_at_min = self.counts.count(self.min_count)
                self.rescans += 1

    def offer(self, x):
        """喂一个样本。返回 True 表示留下，False 表示丢掉。"""
        j = self._bin(x)
        self._increment(j)                         # 先学习：更新密度估计
        p = self.min_count / self.counts[j]        # 在 [0, 1] 内；有格子还没见过样本时为 0
        return self.rng.random() < p               # 再决定：以概率 p 留下


class BalancedResampler:
    """追问变体：只有当 x 所在格子已留下的数量 < (最少格子的已留下数量 + slack) 时才留下。
    各格之间最多相差 slack，但留下的样本彼此不独立。
    slack = 1 最严格；slack 越大，吞吐量越接近 k * P_min。"""

    def __init__(self, lo, hi, k, slack=1):
        self.lo, self.k, self.slack = lo, k, slack
        self.width = (hi - lo) / k
        self.kept = [0] * k
        self.min_kept = 0
        self.n_at_min = k

    def offer(self, x):
        j = min(max(int((x - self.lo) / self.width), 0), self.k - 1)
        c = self.kept[j]
        if c >= self.min_kept + self.slack:
            return False
        self.kept[j] = c + 1
        if c == self.min_kept:
            self.n_at_min -= 1
            if self.n_at_min == 0:
                self.min_kept += 1
                self.n_at_min = self.kept.count(self.min_kept)
        return True


class AdaptiveResampler:
    """追问变体：同时维护 k = 1, 2, 4, ..., k_max 多层直方图（总内存 < 2 k_max）。
    做决定时用 k 不超过 c * N^(1/3) 的最细一层（偏差-方差最优点），
    这样分辨率随 N 变细，直到碰到内存上限。"""

    def __init__(self, lo, hi, k_max, c=0.9, seed=None):
        self.levels, k = [], 1
        while k <= k_max:
            self.levels.append(UniformResampler(lo, hi, k))
            k *= 2
        self.n, self.c = 0, c
        self.rng = random.Random(seed)

    def active_level(self):
        target = self.c * self.n ** (1 / 3)
        h = self.levels[0]
        for cand in self.levels:
            if cand.k <= target:
                h = cand
        return h

    def offer(self, x):
        self.n += 1
        for h in self.levels:                       # 每个样本更新 O(log k) 层
            h._increment(h._bin(x))
        h = self.active_level()
        j = h._bin(x)
        return self.rng.random() < h.min_count / h.counts[j]


def sample_skewed(rng):
    """测试分布 f(x) = (1 + 3x) / 2.5，定义在 [0, 1] 上：f(0) = 0.4，f(1) = 1.6。
    逆 CDF：F(x) = (x + 1.5 x^2) / 2.5，解 F(x) = u 得 x = (-1 + sqrt(1 + 15 u)) / 3。"""
    return (-1 + math.sqrt(1 + 15 * rng.random())) / 3


if __name__ == "__main__":
    src = random.Random(0)
    rs = UniformResampler(0.0, 1.0, k=20, seed=1)
    N = 1_000_000
    kept = [x for x in (sample_skewed(src) for _ in range(N)) if rs.offer(x)]
    print(f"N = {N:,}, kept = {len(kept):,}, acceptance = {len(kept) / N:.4f}")
    hist = [0] * 10
    for x in kept:
        hist[min(int(x * 10), 9)] += 1
    print("kept share per tenth:", [round(h / len(kept), 4) for h in hist])
    print(f"rescans = {rs.rescans}, k * rescans = {rs.k * rs.rescans:,} <= N = {N:,}")
