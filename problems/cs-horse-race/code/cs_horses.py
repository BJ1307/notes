"""第 333 题（citsec onsite）：跑到 12 的赛马。

每个时刻每匹马按自己选的步长要么前进、要么原地不动：
    步长 1：前进的概率 0.75；步长 2：0.375；步长 3：0.25。
到达或越过 12 就结束。目标是严格第一个到（同时到算平局，平局和输一样没有价值）。
"""
from math import comb
import numpy as np

GOAL = 12
OPT = {1: 0.75, 2: 0.375, 3: 0.25}


def finish_pmf(k, T=400, goal=GOAL):
    """固定步长 k 的马到终点所用时刻数的分布：需要 ⌈goal/k⌉ 次成功，是负二项分布。"""
    need = -(-goal // k)
    p = OPT[k]
    pmf = np.zeros(T + 1)
    for t in range(need, T + 1):
        pmf[t] = comb(t - 1, need - 1) * p**need * (1 - p) ** (t - need)
    return pmf


PMF = {k: finish_pmf(k) for k in OPT}


def moments(k):
    t = np.arange(len(PMF[k]))
    m = (t * PMF[k]).sum()
    return m, np.sqrt((t * t * PMF[k]).sum() - m * m)


def head_to_head(a, b, goal=GOAL):
    """a 对 b：(a 严格先到, 同时到, b 严格先到)。两匹马独立。"""
    pa, pb = (PMF[a], PMF[b]) if goal == GOAL else (finish_pmf(a, goal=goal), finish_pmf(b, goal=goal))
    later_b = 1 - np.cumsum(pb)          # P(b 的时刻 > t)
    win = (pa * later_b).sum()
    tie = (pa * pb).sum()
    return win, tie, 1 - win - tie


def strictly_first(a, others):
    """三匹马里 a 严格第一个到的概率。"""
    pa = PMF[a]
    s = np.ones_like(pa)
    for o in others:
        s = s * (1 - np.cumsum(PMF[o]))
    return (pa * s).sum()


def solve(opp, goal=GOAL, start=None):
    """你每个时刻自己选步长，对手固定用 opp。状态 (x, y) = (你的位置, 对手的位置)。
    V[x, y] = 从这里开始你严格先到的最大概率；pol[x, y] = 最优步长。
    “两匹都没动”时状态不变，所以对“至少有一匹动了”取条件概率（除以 1 − 都不动的概率）。"""
    q = OPT[opp]
    V = np.zeros((goal + 1, goal + 1)); pol = np.zeros((goal + 1, goal + 1), int)
    for x in range(goal - 1, -1, -1):
        for y in range(goal - 1, -1, -1):
            best, bk = -1.0, 0
            for k, p in OPT.items():
                val = 0.0
                for mm, pm in ((1, p), (0, 1 - p)):
                    for om, po in ((1, q), (0, 1 - q)):
                        if mm == 0 and om == 0:
                            continue
                        X = min(goal, x + k) if mm else x
                        Y = min(goal, y + opp) if om else y
                        v = 0.0 if Y >= goal else (1.0 if X >= goal else V[X, Y])
                        val += pm * po * v
                val /= 1 - (1 - p) * (1 - q)
                if val > best + 1e-12:
                    best, bk = val, k
            V[x, y], pol[x, y] = best, bk
    return V, pol


def simulate_policy(pol, opp, T=200_000, seed=0):
    """按策略表 pol 跑 T 场，核对 V[0, 0]。"""
    rng = np.random.default_rng(seed)
    x = np.zeros(T, int); y = np.zeros(T, int)
    done = np.zeros(T, bool); win = np.zeros(T, bool)
    while not done.all():
        a = ~done
        k = pol[x[a], y[a]]
        p = np.array([0, 0.75, 0.375, 0.25])[k]
        mx = rng.random(a.sum()) < p
        my = rng.random(a.sum()) < OPT[opp]
        nx = np.where(mx, x[a] + k, x[a]); ny = np.where(my, y[a] + opp, y[a])
        fx, fy = nx >= GOAL, ny >= GOAL
        idx = np.where(a)[0]
        win[idx] = fx & ~fy
        done[idx] = fx | fy
        x[idx], y[idx] = nx, ny
    return win.mean()


def fixed_value(x, y, k, opp, goal=GOAL):
    """从 (x, y) 出发、你一直用步长 k、对手一直用 opp 时你严格先到的概率（小例子用）。"""
    p, q = OPT[k], OPT[opp]
    V = np.zeros((goal + 1, goal + 1))
    for xx in range(goal - 1, -1, -1):
        for yy in range(goal - 1, -1, -1):
            val = 0.0
            for mm, pm in ((1, p), (0, 1 - p)):
                for om, po in ((1, q), (0, 1 - q)):
                    if mm == 0 and om == 0:
                        continue
                    X = min(goal, xx + k) if mm else xx
                    Y = min(goal, yy + opp) if om else yy
                    val += pm * po * (0.0 if Y >= goal else (1.0 if X >= goal else V[X, Y]))
            V[xx, yy] = val / (1 - (1 - p) * (1 - q))
    return V[x, y]
