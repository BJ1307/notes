"""3×3 递增格子游戏（Jane Street onsite 做市题）：规则、计分、几种摆法、模拟、小牌堆上的精确动态规划、做市的盈亏。

格子按行编号：
    0 1 2
    3 4 5
    6 7 8
状态用一个长度 9 的元组，0 表示空格。
"""
import random
from functools import lru_cache

import numpy as np

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8),      # 三行
         (0, 3, 6), (1, 4, 7), (2, 5, 8),      # 三列
         (0, 4, 8), (2, 4, 6)]                 # 主对角线、反对角线
LINE_NAMES = ["上行", "中行", "下行", "左列", "中列", "右列", "主对角线", "反对角线"]
BAND = [1.5, 3.0, 5.5, 8.0, 9.5]               # 按 i+j 分 5 条斜带：1-2、2-4、4-7、7-9、9-10 的中点
BAND2 = [1.0, 3.0, 5.5, 8.0, 10.0]             # 两个角只留给 1 和 10


def deck(nv=10, copies=4):
    return [v for v in range(1, nv + 1) for _ in range(copies)]


def legal(g, cell, v):
    """v 能不能放进 cell：同一行左边已放的都比 v 小、右边的都比 v 大；同一列上面的小、下面的大。"""
    if g[cell]:
        return False
    r, c = divmod(cell, 3)
    for j in range(3):
        w = g[r * 3 + j]
        if w and ((j < c and w >= v) or (j > c and w <= v)):
            return False
    for i in range(3):
        w = g[i * 3 + c]
        if w and ((i < r and w >= v) or (i > r and w <= v)):
            return False
    return True


def legal_cells(g, v):
    return [i for i in range(9) if legal(g, i, v)]


def score(g):
    return sum(sum(g[i] for i in L) for L in LINES if all(g[i] for i in L))


def place(g, cell, v):
    g = list(g)
    g[cell] = v
    return tuple(g)


def remaining(g, nv=10, copies=4):
    """剩下的牌：{牌面: 张数}。"""
    cnt = {v: copies for v in range(1, nv + 1)}
    for x in g:
        if x:
            cnt[x] -= 1
    return {v: c for v, c in cnt.items() if c > 0}


# ---------------- 几种人能执行的摆法 ----------------
def gap(t, cell, v):
    return abs(v - t[cell // 3 + cell % 3])


def survive_next(g, nv=10, copies=4):
    """下一张牌还放得下的概率。"""
    rem = remaining(g, nv, copies)
    if all(g):
        return 1.0
    ok = sum(c for v, c in rem.items() if legal_cells(g, v))
    return ok / sum(rem.values())


def coverage(g, nv=10, copies=4):
    """剩下的每张牌：有地方放算 1，有两个以上地方放再加 0.5。"""
    f = 0.0
    for v, c in remaining(g, nv, copies).items():
        n = len(legal_cells(g, v))
        f += c * ((n >= 1) + 0.5 * (n >= 2))
    return f


def choose(policy, g, v, rng=None):
    L = legal_cells(g, v)
    if not L:
        return None
    if policy == "random":
        return rng.choice(L)
    if policy == "diagfirst":       # 先占对角线（四角 + 中心），放不下才放边上
        key = lambda i: (100 if i % 2 else 0) + gap(BAND, i, v)
    elif policy == "band":          # 离自己的斜带最近
        key = lambda i: gap(BAND, i, v)
    elif policy == "lookahead":     # 下一张最容易放下；一样就按斜带
        key = lambda i: -survive_next(place(g, i, v)) * 1000 + gap(BAND, i, v)
    elif policy == "cover":         # 覆盖 − 3 × 离斜带的距离 + 0.3 × 现在的分数
        key = lambda i: -coverage(place(g, i, v)) + 3 * gap(BAND2, i, v) - 0.3 * score(place(g, i, v))
    else:
        raise ValueError(policy)
    best = L[0]
    for i in L:                     # 和 C++ 一样：严格更好才换，同分取编号小的
        if key(i) < key(best) - 1e-12:
            best = i
    return best


def play(policy, cards, rng=None, chooser=None):
    """按给定顺序发牌玩一局，返回 (最终格子, 分数, 每一步的记录)。"""
    g = (0,) * 9
    log = []
    for v in cards:
        i = chooser(g, v) if chooser else choose(policy, g, v, rng)
        log.append((v, i))
        if i is None:
            break
        g = place(g, i, v)
        if all(g):
            break
    return g, score(g), log


def simulate(policy, n=20000, seed=0):
    rng = random.Random(seed)
    out = np.empty(n)
    for k in range(n):
        d = deck()
        rng.shuffle(d)
        out[k] = play(policy, d, rng)[1]
    return out


# ---------------- 小牌堆上的精确动态规划（用来核对 C++） ----------------
def solve_small(nv, copies, sign=1):
    """V(g) = Σ_v P(下一张是 v) × max（或 min）_格子 V(g + v)；放不下就是现在的分数。"""
    @lru_cache(maxsize=None)
    def V(g):
        if all(g):
            return score(g)
        rem = remaining(g, nv, copies)
        left = sum(rem.values())
        tot = 0.0
        for v, c in rem.items():
            vals = [V(place(g, i, v)) for i in legal_cells(g, v)]
            tot += c / left * ((max(vals) if sign > 0 else min(vals)) if vals else score(g))
        return tot
    return V((0,) * 9), V


# ---------------- 读 C++ 写出的最优价值表 ----------------
class ValueTable:
    """C++ grid_dp 写出的二进制表：每条 8 字节状态（每格 4 位）+ 8 字节价值。用二分查找，省内存。"""

    def __init__(self, path):
        raw = np.fromfile(path, dtype=np.dtype([("k", "<u8"), ("v", "<f8")]))
        order = np.argsort(raw["k"])
        self.k, self.v = raw["k"][order], raw["v"][order]

    @staticmethod
    def key(g):
        return sum(int(x) << (4 * i) for i, x in enumerate(g))

    def __call__(self, g):
        j = np.searchsorted(self.k, self.key(g))
        assert self.k[j] == self.key(g)
        return float(self.v[j])

    def q(self, g, v):
        """每个合法格子放下以后的最优价值。"""
        return {i: self(place(g, i, v)) for i in legal_cells(g, v)}


# ---------------- 做市 ----------------
def market_pnl(center, width, mu):
    """报 center ± width/2、对手知道真实期望 mu 并挑对他有利的一边、而且必须成交：你的期望盈亏。"""
    return width / 2 - abs(center - mu)


def ladder_pnl(widths, center, mus, probs):
    """一次报完一串宽度不同、中心相同的 market，每个都保证成交一笔。mus/probs 是你对真实期望的看法。"""
    mus, probs = np.asarray(mus, float), np.asarray(probs, float)
    return np.array([float(np.sum(probs * (w / 2 - np.abs(center - mus)))) for w in widths])
