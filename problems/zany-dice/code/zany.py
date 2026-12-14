"""第 106 题：Zany dice（Jane Street onsite，Jupyter 编程）。

20 个骰子，第 i 个有 n_i 个面（3 到 1000），每个面上写一个 1 到 10 的均匀随机整数。你只看得到 n_i。
一共掷 1000 次，每次选一个骰子掷，目标是总和最大。

模型：骰子的均值 μ_i = 它所有面的平均。先验 μ_i ≈ N(5.5, 8.25 / n_i)（8.25 是 1..10 均匀分布的方差）。
每掷一次得到的数，近似看成 N(μ_i, 8.25) 的一个观测。于是后验是 N(m, v)：
    m = (5.5·n + S) / (n + k),   v = 8.25 / (n + k)
（k 是掷过的次数，S 是掷出的总和）——“n 个面的骰子，相当于已经看过 n 次平均为 5.5 的结果”。

下面的函数一次模拟很多局（第一维是局），方便比较策略。
"""
import numpy as np

SIG2 = 8.25          # 1..10 均匀整数的方差 (10² − 1) / 12
MU0 = 5.5
N_DICE, ROLLS = 20, 1000


def draw_faces(rng, games, dist="loguniform"):
    """生成 games 局的骰子：面数 n（games, 20）和每个面上的数（games, 20, 1000，只用前 n 个）。"""
    if dist == "loguniform":     # 面数在对数尺度上均匀：小骰子更常见
        n = np.floor(3 * (1000 / 3) ** rng.random((games, N_DICE))).astype(int)
    elif dist == "uniform":      # 面数在 3..1000 上均匀：小骰子很少
        n = rng.integers(3, 1001, size=(games, N_DICE))
    else:
        raise ValueError(dist)
    faces = rng.integers(1, 11, size=(games, N_DICE, 1000), dtype=np.int8)
    mask = np.arange(1000) < n[..., None]
    mu = (faces * mask).sum(-1) / n              # 每个骰子真实的均值
    return n, faces, mu


def roll(rng, n, faces, choice):
    """每局掷选中的那个骰子：随机挑一个面。"""
    g = np.arange(len(choice))
    j = np.floor(rng.random(len(choice)) * n[g, choice]).astype(int)
    return faces[g, choice, j].astype(float)


def posterior(n, k, S):
    """后验均值和方差（正态近似）。"""
    return (MU0 * n + S) / (n + k), SIG2 / (n + k)


# ---------- 策略：输入当前统计量，输出每局选哪个骰子 ----------

def round_robin(t, n, k, S, rng):
    return np.full(len(n), t % N_DICE)


def sample_mean_greedy(t, n, k, S, rng):
    """每个骰子先掷一次，然后永远掷样本均值最高的（不用先验）——最像题目给的“简单起始策略”。"""
    if t < N_DICE:
        return np.full(len(n), t)
    return np.argmax(S / np.maximum(k, 1), axis=1)


def bayes_greedy(t, n, k, S, rng):
    """永远掷后验均值最高的。"""
    m, _ = posterior(n, k, S)
    return np.argmax(m + 1e-9 * rng.random(m.shape), axis=1)


def thompson(t, n, k, S, rng):
    """汤普森抽样：每个骰子从后验里抽一个均值，掷最大的。"""
    m, v = posterior(n, k, S)
    return np.argmax(m + np.sqrt(v) * rng.standard_normal(m.shape), axis=1)


def make_ucb(c):
    """后验均值 + c 倍后验标准差，c 随剩余次数变：剩得越多越愿意探索。"""
    def ucb(t, n, k, S, rng):
        m, v = posterior(n, k, S)
        left = ROLLS - t
        bonus = c * np.sqrt(v * np.log(max(left, 2)))
        return np.argmax(m + bonus + 1e-9 * rng.random(m.shape), axis=1)
    ucb.__name__ = f"ucb_c{c}"
    return ucb


def oracle(mu):
    best = np.argmax(mu, axis=1)
    def f(t, n, k, S, rng):
        return best
    return f


def play(strategy, n, faces, rng, rolls=ROLLS):
    """用 strategy 玩很多局，返回每局的总和。"""
    games = len(n)
    k = np.zeros((games, N_DICE))
    S = np.zeros((games, N_DICE))
    total = np.zeros(games)
    g = np.arange(games)
    for t in range(rolls):
        c = strategy(t, n, k, S, rng)
        y = roll(rng, n, faces, c)
        k[g, c] += 1
        S[g, c] += y
        total += y
    return total


def explore_then_commit(m_each):
    """每个骰子先掷 m_each 次，然后一直掷后验均值最高的。"""
    def etc(t, n, k, S, rng):
        if t < N_DICE * m_each:
            return np.full(len(n), t % N_DICE)
        mm, _ = posterior(n, k, S)
        return np.argmax(mm, axis=1)
    etc.__name__ = f"etc{m_each}"
    return etc


def trace(strategy, n, faces, rng, rolls=ROLLS):
    """只玩一局（n、faces 是一局的数据），记录每一步的选择、掷出的数、后验和指标，用来展示。"""
    n1, f1 = n[None], faces[None]
    k = np.zeros((1, N_DICE)); S = np.zeros((1, N_DICE))
    rows = []
    for t in range(rolls):
        c = int(strategy(t, n1, k, S, rng)[0])
        m, v = posterior(n1, k, S)
        y = float(roll(rng, n1, f1, np.array([c]))[0])
        rows.append((t, c, int(n1[0, c]), y, float(m[0, c]), float(v[0, c])))
        k[0, c] += 1; S[0, c] += y
    return rows, k[0], S[0]


# ---------- 拓展 ----------

def make_ucb_fixed(c):
    """拓展 1：探索奖励里用固定的 ln(1000)，不随剩余次数变小。"""
    def ucb(t, n, k, S, rng):
        m, v = posterior(n, k, S)
        bonus = c * np.sqrt(v * np.log(ROLLS))
        return np.argmax(m + bonus + 1e-9 * rng.random(m.shape), axis=1)
    return ucb


def mean_tail_exact(n, thresh=7.0):
    """拓展 2：n 个面（每个面是 1 到 10 的均匀整数）的平均值不低于 thresh 的精确概率（卷积）。"""
    p = np.zeros(1); p[0] = 1.0
    face = np.full(10, 0.1)
    for _ in range(n):
        p = np.convolve(p, face)                      # p[j] 是和等于 j + 已加的面数 的概率
    sums = np.arange(len(p)) + n                      # 每个面最小是 1
    return float(p[sums >= thresh * n - 1e-9].sum())
