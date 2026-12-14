"""Monopoly 加倍：连续时间里的加倍方块（doubling cube）。

胜率 p 是 [0, 1] 上连续的鞅，从 1/2 出发，碰到 0 或 1 就结算。
每人先放 1 元，赢的人拿走整个池子，所以不加倍时输赢是 -1 或 +1。
所有“价值”都以当前底注为单位、从我们的角度算：+1 表示赢一份底注。
"""
from fractions import Fraction as Fr

import numpy as np

HALF = Fr(1, 2)


# ---------- 第 1 问：只有对方能加倍（跟注以后谁也不能再加倍） ----------
def call_value(q):
    """面对加倍并跟注：底注变 2，以后没有决策，期望 2(2q - 1)。"""
    return 2 * (2 * q - 1)


def take_point():
    """跟注 = 弃牌：2(2q - 1) = -1，解出 q = 1/4。"""
    return Fr(1, 4)


# ---------- 第 2 问：只有我们能加倍 ----------
def double_payoff(p):
    """我们在 p 加倍。对方在“跟”（我们得 2(2p - 1)）和“弃”（我们得 1）里选对我们更差的。"""
    return min(call_value(p), 1)


def ev_double_at(a, p0=HALF):
    """从 p0 出发，第一次碰到 a 就加倍（a >= p0）。碰到 a 的概率是 p0 / a。"""
    hit = p0 / a
    return hit * double_payoff(a) + (1 - hit) * (-1)


def value_only_we(p):
    """最优策略的价值：从 (0, -1) 到 (3/4, 1) 的直线，3/4 以上是 1。"""
    return min(Fr(1), -1 + Fr(8, 3) * p)


def table_only_we(ps):
    """第 2b 问：每个胜率下，防守方跟/弃的期望，进攻方现在加倍/继续等的期望。"""
    rows = []
    for p in ps:
        call = 2 * (2 * (1 - p) - 1)          # 防守方跟注（他的胜率是 1 - p）
        fold = -1
        defend = max(call, fold)              # 防守方选对自己好的
        double_now = -defend                  # 零和：进攻方得到相反数
        wait = value_only_we(p)
        rows.append((p, call, fold, double_now, wait))
    return rows


# ---------- 第 3 问：双方都能加倍，跟注的人拿到加倍权 ----------
def owner_value(p, x):
    """拥有加倍权、在 x 加倍、对方在 x 刚好无差别：从 (0, -1) 到 (x, 1) 的直线。"""
    return min(1.0, -1 + 2 * p / x)


def solve_both(lo=0.5, hi=1.0, iters=60):
    """跟注点：跟注的人以 1 - x 的胜率拿到加倍权、底注 2，价值 2 * owner_value(1 - x, x)；令它等于 -1。"""
    f = lambda x: 2 * owner_value(1 - x, x) + 1     # x 越大，跟注越亏，f 递减
    for _ in range(iters):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return (lo + hi) / 2


def centered_value(p, x=0.8):
    """双方都能加倍、谁也没加倍过：在 [1 - x, x] 上从 -1 线性升到 1。"""
    return float(np.clip(-1 + 2 * (p - (1 - x)) / (2 * x - 1), -1, 1))


# ---------- 用网格上的随机游走验证（离散的鞅，步长正好落在门槛上） ----------
def _cont(V):
    """继续等一步：胜率等概率上下走一格，价值取两个邻居的平均。两端固定。"""
    W = V.copy()
    W[1:-1] = (V[:-2] + V[2:]) / 2
    return W


def solve_grid(N=40, tol=1e-13, max_iter=200_000):
    """值迭代。O：我们有加倍权；T：对方有；C：都有（居中）；O1、T1：只有一方能加倍一次。"""
    p = np.arange(N + 1) / N
    O, T, C, O1, T1 = (2 * p - 1 for _ in range(5))
    once = 2 * (2 * p - 1)                       # 跟注后谁也不能再加倍
    for it in range(max_iter):
        us = np.minimum(1.0, 2 * T)              # 我们加倍：他弃（+1）或跟（他拿权，2T）
        them = np.maximum(-1.0, 2 * O)           # 他加倍：我们弃（-1）或跟（我们拿权，2O）
        new = [np.maximum(_cont(O), us),
               np.minimum(_cont(T), them),
               np.maximum(us, np.minimum(_cont(C), them)),
               np.maximum(_cont(O1), np.minimum(1.0, once)),
               np.minimum(_cont(T1), np.maximum(-1.0, once))]
        for V in new:
            V[0], V[-1] = -1.0, 1.0
        diff = max(np.abs(a - b).max() for a, b in zip(new, (O, T, C, O1, T1)))
        O, T, C, O1, T1 = new
        if diff < tol:
            break
    return {"p": p, "O": O, "T": T, "C": C, "O1": O1, "T1": T1, "iters": it}


def grid_thresholds(sol, tol=1e-9):
    """从值函数里读出门槛：最小的、跟注不比弃牌差的 p；最小的、加倍不比等待差的 p。"""
    p, O, T, C, O1 = sol["p"], sol["O"], sol["T"], sol["C"], sol["O1"]
    once = 2 * (2 * p - 1)
    return {"take_one": p[np.argmax(once >= -1 - tol)],
            "double_one": p[np.argmax(np.minimum(1, once) >= O1 - tol)],
            "take_both": p[np.argmax(2 * O >= -1 - tol)],
            "double_owner": p[np.argmax(np.minimum(1, 2 * T) >= O - tol)],
            "double_centered": p[np.argmax(np.minimum(1, 2 * T) >= C - tol)]}


def policy_ev(x_us, take_us=0.2, x_them=0.8, take_them=0.2, N=40, tol=1e-12):
    """双方都能加倍，策略固定：我们在 p >= x_us 加倍、p >= take_us 才跟；
    对方在他的胜率 >= x_them 加倍、他的胜率 >= take_them 才跟。返回居中时 p = 1/2 的期望。"""
    p = np.arange(N + 1) / N
    eps = 1e-12
    he_takes = (1 - p) >= take_them - eps
    we_take = p >= take_us - eps
    we_dbl = p >= x_us - eps
    he_dbl = (1 - p) >= x_them - eps
    O, T, C = (2 * p - 1 for _ in range(3))
    for _ in range(500_000):
        us = np.where(he_takes, 2 * T, 1.0)
        them = np.where(we_take, 2 * O, -1.0)
        nO = np.where(we_dbl, us, _cont(O))
        nT = np.where(he_dbl, them, _cont(T))
        nC = np.where(we_dbl, us, np.where(he_dbl, them, _cont(C)))
        for V in (nO, nT, nC):
            V[0], V[-1] = -1.0, 1.0
        diff = max(np.abs(nO - O).max(), np.abs(nT - T).max(), np.abs(nC - C).max())
        O, T, C = nO, nT, nC
        if diff < tol:
            break
    return C[N // 2]


def simulate_only_we(levels, games=20_000, N=40, seed=0):
    """第 2 问的蒙特卡洛：同一批路径，对每个加倍点 a 算平均收益（配对比较）。"""
    rng = np.random.default_rng(seed)
    pos = np.full(games, N // 2)
    top = pos.copy()                                  # 碰到 0 之前走到过的最高点
    alive = np.ones(games, bool)
    while alive.any():
        step = rng.choice((-1, 1), size=alive.sum())
        pos[alive] += step
        top = np.maximum(top, pos)
        alive = (pos > 0) & (pos < N)
    win = np.where(pos == N, 1.0, -1.0)
    out = []
    for a in levels:
        hit = top >= round(a * N)
        if a <= 0.75:                                 # 他跟：底注 2，打到底
            pay = np.where(hit, 2 * win, -1.0)
        else:                                         # 他弃：我们拿 +1
            pay = np.where(hit, 1.0, -1.0)
        out.append((pay.mean(), pay.std() / np.sqrt(games)))
    return out


def score_game_value(n):
    """胜率会跳的版本：n 步 ±1 的比分游戏（n 为奇数），最后比分为正就赢；只有我们能加倍。"""
    from math import comb
    final = np.where(np.arange(-n, n + 1, 2) > 0, 1.0, -1.0)
    V = final
    for t in range(n - 1, -1, -1):
        r = n - t
        s = np.arange(-t, t + 1, 2)
        pw = np.array([sum(comb(r, k) for k in range(r + 1) if si + 2 * k - r > 0) / 2 ** r for si in s])
        cont = (V[:-1] + V[1:]) / 2
        V = np.maximum(cont, np.minimum(1.0, 2 * (2 * pw - 1)))
    return V[0]


# ---------- 拓展 ----------

def _iterate(step, V, tol=1e-13, max_iter=400_000):
    for _ in range(max_iter):
        W = step(V)
        if np.max(np.abs(W - V)) < tol:
            return W
        V = W
    return V


def solve_vs_take(t, N=40):
    """拓展 2：只有我们能加倍，对方在自己胜率不低于 t 时跟（t 不一定是 1/4）。
    值迭代给出所有策略里的最优价值（不假设门槛策略）。返回 (网格, 价值)。"""
    p = np.arange(N + 1) / N
    pay = np.where(1 - p >= t - 1e-12, 2 * (2 * p - 1), 1.0)       # 他跟：底注 2；他弃：+1
    V = _iterate(lambda V: np.maximum(_cont(V), pay), 2 * p - 1)
    return p, V


def solve_one_double(N=40):
    """拓展 3：双方都能加倍，但整局只能加倍一次。返回 (网格, 居中时的价值)。"""
    p = np.arange(N + 1) / N
    after = 2 * (2 * p - 1)                                          # 加倍、对方跟以后没人能再加倍
    us = np.minimum(1.0, after)                                      # 我们加倍：他在跟和弃里挑对我们差的
    them = np.maximum(-1.0, after)                                   # 他加倍：我们挑对自己好的
    V = _iterate(lambda V: np.maximum(us, np.minimum(_cont(V), them)), 2 * p - 1)
    return p, V


def simulate_both(games=200_000, N=40, lo=8, hi=32, seed=0):
    """拓展 4：双方都按 80/20 玩（网格 40 格，0.2 和 0.8 是格点）。返回每局的加倍次数 K 和收益 ±2^K。"""
    rng = np.random.default_rng(seed)
    pos = np.full(games, N // 2)
    owner = np.zeros(games, int)          # 0 居中，1 我们有权，2 对方有权
    k = np.zeros(games, int)
    alive = np.ones(games, bool)
    while alive.any():
        idx = np.flatnonzero(alive)
        pos[idx] += rng.choice((-1, 1), len(idx))
        up = alive & (pos == hi) & (owner != 2)       # 我们加倍（居中或我们有权），对方跟、拿权
        owner[up] = 2; k[up] += 1
        dn = alive & (pos == lo) & (owner != 1)       # 对方加倍，我们跟、拿权
        owner[dn] = 1; k[dn] += 1
        alive &= (pos > 0) & (pos < N)
    pay = np.where(pos == N, 1.0, -1.0) * 2.0 ** k
    return k, pay
