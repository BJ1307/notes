"""3×3 递增格子游戏（Jane Street onsite 做市题）：规则、计分、每个空格的“窗口”、纸笔规则的每一项、几种摆法、模拟、做市的盈亏。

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


CELL = ["左上", "上中", "右上", "左中", "中心", "右中", "左下", "下中", "右下"]


def window(g, cell):
    """空格 cell 现在能放哪些数：只看同一行、同一列已放的牌，结果是一段连续的数 (lo, hi)；放不了任何数返回 None。"""
    ok = [u for u in range(1, 11) if legal(g, cell, u)]
    return (ok[0], ok[-1]) if ok else None


def explain(g, v, nv=10, copies=4):
    """纸笔规则的每一项：对每个能放的格子，假装放下去，算
    A = 剩下的牌里“至少有一个地方放”的张数，B = “至少有两个地方放”的张数，
    离自然区的距离、马上得的分，以及总分 A + 0.5B − 3 × 距离 + 0.3 × 马上得的分。"""
    rows = []
    for i in legal_cells(g, v):
        h = place(g, i, v)
        A = B = 0
        for u, c in remaining(h, nv, copies).items():
            n = len(legal_cells(h, u))
            A += c * (n >= 1)
            B += c * (n >= 2)
        d, gain = gap(BAND2, i, v), score(h) - score(g)
        rows.append(dict(cell=i, name=CELL[i], A=A, B=B, dist=d, gain=gain, total=A + 0.5 * B - 3 * d + 0.3 * gain,
                         windows={CELL[j]: window(h, j) for j in range(9) if not h[j]}))
    return rows


def choose(policy, g, v, rng=None, nv=10, copies=4):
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
        key = lambda i: -survive_next(place(g, i, v), nv, copies) * 1000 + gap(BAND, i, v)
    elif policy == "paper":         # 纸笔规则：覆盖 − 3 × 离自然区的距离 + 0.3 × 马上得的分
        key = lambda i: -coverage(place(g, i, v), nv, copies) + 3 * gap(BAND2, i, v) - 0.3 * score(place(g, i, v))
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


# ---------------- 小牌堆上精确算一种摆法（用来核对 C++） ----------------
def evaluate_small(policy, nv, copies):
    """一种摆法的精确期望：E(g) = Σ_v P(下一张是 v) × E(g + 这种摆法选的格子)；放不下就是现在的分数。"""
    @lru_cache(maxsize=None)
    def E(g):
        if all(g):
            return score(g)
        rem = remaining(g, nv, copies)
        left = sum(rem.values())
        tot = 0.0
        for v, c in rem.items():
            L = legal_cells(g, v)
            if not L:
                tot += c / left * score(g)
            elif policy == "random":
                tot += c / left * sum(E(place(g, i, v)) for i in L) / len(L)
            else:
                tot += c / left * E(place(g, choose(policy, g, v, nv=nv, copies=copies), v))
        return tot
    return E((0,) * 9)


# ---------------- 做市 ----------------
def market_pnl(center, width, mu):
    """报 center ± width/2、对手知道真实期望 mu 并挑对他有利的一边、而且必须成交：你的期望盈亏。"""
    return width / 2 - abs(center - mu)


def ladder_pnl(widths, center, mus, probs):
    """一次报完一串宽度不同、中心相同的 market，每个都保证成交一笔。mus/probs 是你对真实期望的看法。"""
    mus, probs = np.asarray(mus, float), np.asarray(probs, float)
    return np.array([float(np.sum(probs * (w / 2 - np.abs(center - mus)))) for w in widths])
