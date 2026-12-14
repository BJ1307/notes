"""骰子游戏：10 个看不出区别的骰子 d10..d100，每掷一次 1 块，第一次掷出 60 得 100 块；
也可以对一个骰子付它的面数，一次拿到它的全部数字（roll everything）。

这里放页面要用的精确计算（指数表、后验）和调用 C++ 模拟的函数。"""
import subprocess
from fractions import Fraction as Fr

import numpy as np

D = 10
SIZES = [10 * v for v in range(1, D + 1)]


def p60_fresh():
    """随便拿一个骰子掷一次，正好出 60 的概率：1/10 × (1/60 + 1/70 + 1/80 + 1/90 + 1/100)。"""
    return sum(Fr(1, 10) * Fr(1, n) for n in SIZES if n >= 60)


def roll_class_probs(post):
    """给定面数的后验 post[v]（v = 1..10），掷一次：出 60 的概率，和落在第 c 段（不含 60）的概率 pc[c]。
    第 c 段是 10(c−1)+1 .. 10c；第 6 段去掉 60 只有 9 个数。"""
    p60 = sum(post[v] / (10 * v) for v in range(6, D + 1))
    pc = np.zeros(D + 1)
    for v in range(1, D + 1):
        for c in range(1, v + 1):
            pc[c] += post[v] * (9 if c == 6 else 10) / (10 * v)
    return p60, pc


def post_indep(L, k):
    """只看这个骰子自己（先验在 10 种面数上均匀）：掷过 k 次、最大数在第 L 段时的后验。"""
    lo = max(L, 1)
    w = np.array([0.0] + [(lo / v) ** k if v >= lo else 0.0 for v in range(1, D + 1)])
    return w / w.sum()


def index_table(kmax=240, rgrid=None):
    """指数 R*(L, k)：只玩这一个骰子、可以随时放弃时，“每中一次平均花多少钱”的最小值。
    做法：对一串奖金 R，从 k = kmax 往回倒推 W_R(L, k) = max(0, −1 + p60·R + Σ pc·W_R)，
    R* 是让 W_R(L, k) > 0 的最小 R。返回形状 (11, kmax + 1) 的数组，不值得掷的记成 inf。"""
    rgrid = np.arange(55.0, 400.0001, 0.05) if rgrid is None else rgrid
    p60 = np.zeros((D + 1, kmax + 1)); pc = np.zeros((D + 1, kmax + 1, D + 1))
    for L in range(D + 1):
        for k in range(kmax + 1):
            p60[L, k], pc[L, k] = roll_class_probs(post_indep(L, k))
    nxt = np.maximum.outer(np.arange(D + 1), np.arange(D + 1))     # 下一状态的 L = max(L, c)
    R = rgrid[:, None]
    W = np.where(np.arange(D + 1)[None, :] >= 6, np.maximum(0, R - 10 * np.arange(D + 1)[None, :]), 0.0)
    rstar = np.full((D + 1, kmax + 1), np.inf)
    for k in range(kmax, -1, -1):
        cont = -1 + p60[None, :, k] * R + np.einsum("lc,rlc->rl", pc[:, k, :], W[:, nxt])
        W = np.maximum(0, cont)
        pos = W > 1e-9
        first = np.where(pos.any(axis=0), rgrid[np.argmax(pos, axis=0)], np.inf)
        rstar[:, k] = first
    return rstar


def marginals(L, k):
    """真实游戏里 10 个骰子是 d10..d100 的一个排列。给每个骰子的 (L, k)，算 P(第 j 个是 10v)。
    用子集动态规划：F 是前 j 个骰子用掉一组面数的权重和，G 是后面的骰子用剩下面数的权重和。"""
    w = np.zeros((D, D + 1))
    for j in range(D):
        lo = max(L[j], 1)
        for v in range(lo, D + 1):
            w[j, v] = (lo / v) ** k[j]
    full = (1 << D) - 1
    F = [dict() for _ in range(D + 1)]; F[0][0] = 1.0
    for j in range(D):
        for m, f in F[j].items():
            for v in range(1, D + 1):
                if not (m >> (v - 1)) & 1 and w[j, v] > 0:
                    F[j + 1][m | 1 << (v - 1)] = F[j + 1].get(m | 1 << (v - 1), 0.0) + f * w[j, v]
    G = [dict() for _ in range(D + 1)]; G[D][full] = 1.0
    for j in range(D - 1, -1, -1):
        for m in F[j]:
            G[j][m] = sum(w[j, v] * G[j + 1].get(m | 1 << (v - 1), 0.0) for v in range(1, D + 1) if not (m >> (v - 1)) & 1)
    post = np.zeros((D, D + 1))
    for j in range(D):
        for m, f in F[j].items():
            for v in range(1, D + 1):
                if not (m >> (v - 1)) & 1:
                    post[j, v] += f * w[j, v] * G[j + 1].get(m | 1 << (v - 1), 0.0)
        post[j] /= post[j].sum()
    return post


def run(exe, mode, games, seed=1, M=64, g0=0):
    """调用 C++：返回每局的总花费、掷的次数、是否中途放弃。"""
    out = subprocess.run([str(exe), mode, str(games), str(seed), str(M), str(g0)], capture_output=True, text=True, check=True).stdout
    a = np.array([[float(x) for x in line.split()] for line in out.strip().splitlines()])
    return a[:, 0], a[:, 1].astype(int), a[:, 2].astype(int)


def table(exe):
    """调用 C++ 输出的指数表（前 61 列）。"""
    out = subprocess.run([str(exe), "table"], capture_output=True, text=True, check=True).stdout
    rows = [line.split() for line in out.strip().splitlines()]
    t = np.array([[float(x) for x in r[1:]] for r in rows])
    return np.where(t < 0, np.inf, t)


def first_roll_split():
    """拿一个新骰子掷一次：出 60、落在 51–59、61–70、> 70、≤ 50 的概率（精确分数）。"""
    p = {"60": Fr(0), "51–59": Fr(0), "61–70": Fr(0), "> 70": Fr(0), "≤ 50": Fr(0)}
    for n in SIZES:
        q = Fr(1, 10 * n)
        p["≤ 50"] += q * min(n, 50)
        if n >= 60:
            p["60"] += q; p["51–59"] += 9 * q
        if n >= 70:
            p["61–70"] += 10 * q
        if n > 70:
            p["> 70"] += q * (n - 70)
    return p


def renewal_cost(m, commit_forever=False):
    """考场上的近似（把每次找新骰子都当成从无穷多个新骰子里拿）：
    一个个掷新骰子，第一次掷出 51..10m 的骰子当作候选，之后一直掷它；
    如果它掷出大于 10m 的数就扔掉、重新找（commit_forever=True 时不扔）。
    返回期望总花费（用“一轮的期望花费 ÷ 一轮成功的概率”）。"""
    p60 = sum(Fr(1, 10 * n) for n in SIZES if n >= 60)
    # 第一次掷出 51..10m（不含 60）的概率，以及这时骰子是 N 的权重
    w = {n: Fr(0) for n in SIZES}
    for n in SIZES:
        for r in range(51, 10 * m + 1):
            if r != 60 and r <= n:
                w[n] += Fr(1, 10 * n)
    q = sum(w.values())
    search_cost = 1 / (p60 + q)
    p_direct = p60 / (p60 + q)
    cand_cost, cand_win = Fr(0), Fr(0)
    for n, wn in w.items():
        if wn == 0:
            continue
        pn = wn / q
        if commit_forever or n <= 10 * m:              # 不会掷出大于 10m 的数：一直掷到 60
            cand_cost += pn * n; cand_win += pn
        else:                                           # 每掷一次：1/n 出 60，(n − 10m)/n 被扔掉
            stop = Fr(1, n) + Fr(n - 10 * m, n)
            cand_cost += pn / stop; cand_win += pn * Fr(1, n) / stop
    cycle_cost = search_cost + (1 - p_direct) * cand_cost
    cycle_win = p_direct + (1 - p_direct) * cand_win
    if commit_forever:
        return float(cycle_cost)
    return float(cycle_cost / cycle_win)


def trace(exe, mode, seed, g0=0):
    """跑一局并返回每一掷：(骰子编号, 真实面数, 点数或 'E')。"""
    import os
    r = subprocess.run([str(exe), mode, "1", str(seed), str(g0)], capture_output=True, text=True, check=True,
                       env=dict(os.environ, TRACE="1"))
    out = []
    for line in r.stderr.strip().splitlines():
        j, n, x = line.split()
        out.append((int(j), int(n), x if x == "E" else int(x)))
    return out


# ---------- 拓展 ----------

def two_dice(games=200_000, seed=0):
    """拓展 2：只有 d60 和 d100 两个骰子，看不出哪个是哪个。策略：一直掷第一个，
    掷出 61 以上就知道它是 d100，换另一个（d60）掷到出 60。返回每局的总花费。"""
    rng = np.random.default_rng(seed)
    first = rng.choice([60, 100], games)
    cost = np.zeros(games)
    for g in range(games):
        n, c = first[g], 0
        while True:
            c += 1
            x = rng.integers(1, n + 1)
            if x == 60:
                break
            if x > 60:                                     # 第一个是 d100：换 d60
                c += rng.geometric(1 / 60)
                break
        cost[g] = c
    return cost
