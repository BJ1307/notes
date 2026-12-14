"""抽 3 留 1：第 1 问的精确计算；技能卡版本的计分规则（和 C++ 一致）；调用 C++ 模拟；逐张交易和盈亏。"""
import subprocess
from fractions import Fraction as Fr
from math import comb

import numpy as np

COLORS = "红蓝绿"
NAMES = [f"{COLORS[c // 5]}{c % 5 + 1}" for c in range(15)] + [
    "集齐蓝 1–5", "集齐数字 1–5", "每张红 +4", "每色最小翻倍", "没有 4", "2 多于 4", "取两张", "未知 A", "未知 B"]
BLUE5, ALL5, RED4, MINX2, NO4, TWO_GT_FOUR, EXTRA, UNK_A, UNK_B = range(15, 24)
SKILLS = list(range(15, 24))


# ---------- 第 1 问：15 张数字牌，5 轮 ----------
def e_max3(counts):
    """counts[v] 是数值为 v 的牌有几张（v = 0 表示空白，算 0 分）。随机抽 3 张，最大值的期望。
    用尾部公式：E[max] = Σ_{k≥0} P(max > k) = Σ_k [1 - C(≤k 的张数, 3) / C(总张数, 3)]。"""
    total = sum(counts.values())
    top = max(counts)
    out = Fr(0)
    for k in range(0, top):
        le = sum(c for v, c in counts.items() if v <= k)
        out += 1 - Fr(comb(le, 3), comb(total, 3))
    return out


def q1_distribution():
    """精确分布：每轮留下最大的那张（第 2.1 节证明这是最优），按剩余牌的张数做动态规划。"""
    dist = {(3, 3, 3, 3, 3): {0: Fr(1)}}               # 状态：数字 1–5 各剩几张 → {当前得分: 概率}
    for _ in range(5):
        nxt = {}
        for cnt, sd in dist.items():
            m = sum(cnt)
            for a in _draws(cnt):                       # a[v]：这一轮抽到几张数字 v+1
                p = Fr(np.prod([comb(cnt[v], a[v]) for v in range(5)]), comb(m, 3))
                mx = max(v + 1 for v in range(5) if a[v])
                new = tuple(cnt[v] - a[v] for v in range(5))
                tgt = nxt.setdefault(new, {})
                for s, q in sd.items():
                    tgt[s + mx] = tgt.get(s + mx, 0) + p * q
        dist = nxt
    final = {}
    for sd in dist.values():
        for s, q in sd.items():
            final[s] = final.get(s, 0) + q
    return dict(sorted(final.items()))


def _draws(cnt):
    """所有“这一轮 3 张牌里各数字有几张”的组合。"""
    out = []
    for a0 in range(min(cnt[0], 3) + 1):
        for a1 in range(min(cnt[1], 3 - a0) + 1):
            for a2 in range(min(cnt[2], 3 - a0 - a1) + 1):
                for a3 in range(min(cnt[3], 3 - a0 - a1 - a2) + 1):
                    a4 = 3 - a0 - a1 - a2 - a3
                    if a4 <= cnt[4]:
                        out.append((a0, a1, a2, a3, a4))
    return out


def numbers_only_baseline():
    """技能卡版本里如果完全不管技能（技能卡算 0 分）：8 轮各留最大值。"""
    return 8 * e_max3({0: 9, 1: 3, 2: 3, 3: 3, 4: 3, 5: 3})


# ---------- 技能卡版本的计分（和 cards.cpp 的 score 一致） ----------
def score(hand, blank=(1 << UNK_A) | (1 << UNK_B)):
    has = lambda c: (hand >> c) & 1
    live = lambda s: has(s) and not ((blank >> s) & 1)
    nums = [(c // 5, c % 5 + 1) for c in range(15) if has(c)]
    s = sum(n for _, n in nums)
    present = {n for _, n in nums}
    blue = {n for col, n in nums if col == 1}
    if live(BLUE5) and blue == {1, 2, 3, 4, 5}:
        s += 25
    if live(ALL5) and present == {1, 2, 3, 4, 5}:
        s += 20
    if live(RED4):
        s += 4 * sum(col == 0 for col, _ in nums)
    if live(MINX2):
        s += sum(min(n for col, n in nums if col == k) for k in range(3) if any(col == k for col, _ in nums))
    c2, c4 = sum(n == 2 for _, n in nums), sum(n == 4 for _, n in nums)
    if live(NO4) and c4 == 0:
        s += 10
    if live(TWO_GT_FOUR) and c2 > c4:
        s += 10
    return s


def run(exe, mode, games, seed, K=16, blank=0):
    """调用 C++：返回每局得分和留下的牌（24 位掩码）。"""
    out = subprocess.run([str(exe), mode, str(games), str(seed), str(K), str(blank)],
                         capture_output=True, text=True, check=True).stdout
    a = np.array([[int(x) for x in line.split()] for line in out.splitlines() if line.strip()], dtype=np.int64)
    return a[:, 0], a[:, 1]


def trace(exe, mode, seed, K=16):
    """打一局并返回每一轮：(轮次, 抽到的 3 张, 这一轮之后的手牌掩码)。"""
    import os
    r = subprocess.run([str(exe), mode, "1", str(seed), str(K), "0"], capture_output=True, text=True, check=True,
                       env={**os.environ, "TRACE": "1"})
    rows = [[int(x) for x in line.split()] for line in r.stderr.splitlines() if line.strip()]
    return [(a[0], a[1:4], a[4]) for a in rows]


def kept(masks):
    """每局每张牌有没有被留下：形状 (局数, 24) 的 0/1 矩阵。"""
    return ((np.asarray(masks)[:, None] >> np.arange(24)) & 1).astype(np.int8)


# ---------- 第 3、4 问：逐张交易，以及总盈亏 ----------
def decide(p, n=10, bid=3, ask=4, margin=0.0):
    """次数的期望 n·p 高于卖价（加安全边际）就买，低于买价（减安全边际）就卖。"""
    e = n * np.asarray(p)
    return np.where(e > ask + margin, 1, np.where(e < bid - margin, -1, 0))   # 1 买，-1 卖，0 不做


def pnl_samples(K, side, n=10, reps=20000, bid=3, ask=4, seed=0):
    """从模拟的牌局里有放回地抽 n 局当作“那 10 局”，算总盈亏的分布。
    买入一张牌：得 次数 − 4；卖出：得 3 − 次数。"""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(K), size=(reps, n))
    counts = K[idx].sum(axis=1)                          # (reps, 24)：每张牌在这 n 局里被选了几次
    gain = np.where(side == 1, counts - ask, np.where(side == -1, bid - counts, 0))
    return gain.sum(axis=1)


# ---------- 拓展 ----------

def q1_return_variant(policy="best", rounds=5):
    """拓展 1：第 1 问的变体：每轮抽 3 张，留 1 张、扔 1 张、另 1 张放回牌堆。
    状态是 1 到 5 各剩几张（最多各 3 张）。policy："best" 留和放回都最优；
    "max_mid" 留最大、放回中间那张；"max_min" 留最大、放回最小那张。返回期望得分（精确分数）。"""
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def V(cnt, r):
        if r == 0:
            return Fr(0)
        m = sum(cnt)
        tot = Fr(0)
        for a in _draws(cnt):
            p = Fr(int(np.prod([comb(cnt[v], a[v]) for v in range(5)])), comb(m, 3))
            hand = sorted(v for v in range(5) for _ in range(a[v]))      # 0 表示数字 1
            after = list(cnt)
            for v in hand:
                after[v] -= 1
            if policy == "best":
                opts = set()
                for i in range(3):
                    for j in range(3):
                        if i != j:
                            opts.add((hand[i], hand[j]))                  # (留下的, 放回的)
            elif policy == "max_mid":
                opts = {(hand[2], hand[1])}
            else:
                opts = {(hand[2], hand[0])}
            best = None
            for keep, back in opts:
                nxt = list(after); nxt[back] += 1
                val = keep + 1 + V(tuple(nxt), r - 1)
                best = val if best is None or val > best else best
            tot += p * best
        return tot

    return V((3, 3, 3, 3, 3), rounds)
