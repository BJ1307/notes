"""抛硬币直到第一次出现某个模式：状态方程（马尔可夫链）求期望、精确分布、模拟。只用来核对页面里的手算。"""
from fractions import Fraction as F
from itertools import product
import random


def step(pattern, state, c):
    """已经匹配了模式的前 state 个字母，再来一个字母 c：新的匹配长度（取“既是已看到的结尾、又是模式开头”的最长一段）。"""
    s = pattern[:state] + c
    for k in range(min(len(s), len(pattern)), -1, -1):
        if s.endswith(pattern[:k]):
            return k
    return 0


def transitions(pattern):
    """状态 0..L−1 的转移表：{状态: (遇到 H 去哪, 遇到 T 去哪)}。"""
    L = len(pattern)
    return {s: (step(pattern, s, "H"), step(pattern, s, "T")) for s in range(L)}


def expected_wait(pattern, p=F(1, 2)):
    """解状态方程 E_s = 1 + p E_{H 后} + q E_{T 后}，E_L = 0。用分数做高斯消元。"""
    L = len(pattern)
    q = 1 - p
    tr = transitions(pattern)
    A = [[F(0)] * L for _ in range(L)]
    b = [F(1)] * L
    for s in range(L):
        A[s][s] += 1
        for nxt, pr in ((tr[s][0], p), (tr[s][1], q)):
            if nxt < L:
                A[s][nxt] -= pr
    for i in range(L):
        piv = next(r for r in range(i, L) if A[r][i] != 0)
        A[i], A[piv] = A[piv], A[i]
        b[i], b[piv] = b[piv], b[i]
        for r in range(L):
            if r != i and A[r][i] != 0:
                f = A[r][i] / A[i][i]
                A[r] = [x - f * y for x, y in zip(A[r], A[i])]
                b[r] -= f * b[i]
    return [b[s] / A[s][s] for s in range(L)]


def wait_dist(pattern, kmax):
    """P(T = k)，k = 1..kmax：在状态上做概率的前推。"""
    L = len(pattern)
    tr = transitions(pattern)
    prob = {0: F(1)}
    out = []
    for _ in range(kmax):
        new, hit = {}, F(0)
        for s, pr in prob.items():
            for nxt in tr[s]:
                if nxt == L:
                    hit += pr / 2
                else:
                    new[nxt] = new.get(nxt, F(0)) + pr / 2
        out.append(hit)
        prob = new
    return out


def all_patterns(L=3):
    return ["".join(t) for t in product("HT", repeat=L)]


def occurrences(seq, pattern):
    """长序列里模式出现的结束位置（允许重叠）。"""
    L = len(pattern)
    return [i + L for i in range(len(seq) - L + 1) if seq[i:i + L] == pattern]


def simulate(pattern, games=200000, seed=0):
    rng = random.Random(seed)
    tot = 0
    for _ in range(games):
        last, n = "", 0
        while not last.endswith(pattern):
            last = (last + rng.choice("HT"))[-len(pattern):]
            n += 1
        tot += n
    return tot / games
