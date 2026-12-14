"""第 363 题：对称随机游走在 -N 和 N 被吸收：期望步数、玩这个游戏值多少钱、带中间奖励的最优停止。"""
import numpy as np


def expected_steps_linear(N):
    """解 m(i) = 1 + (m(i-1) + m(i+1)) / 2，m(±N) = 0。返回 i = -N..N 的 m。"""
    n = 2 * N + 1
    A = np.zeros((n, n)); b = np.zeros(n)
    for k in range(n):
        if k in (0, n - 1):
            A[k, k] = 1
        else:
            A[k, k] = 1; A[k, k - 1] = -0.5; A[k, k + 1] = -0.5; b[k] = 1
    return np.linalg.solve(A, b)


def simulate_steps(N, i, trials=100_000, seed=0):
    rng = np.random.default_rng(seed)
    pos = np.full(trials, i); steps = np.zeros(trials, dtype=int); alive = np.abs(pos) < N
    while alive.any():
        pos[alive] += rng.choice((-1, 1), alive.sum())
        steps[alive] += 1
        alive = np.abs(pos) < N
    return steps, pos


def fair_price(i, N, r_minus, r_plus):
    p_up = (i + N) / (2 * N)
    return p_up * r_plus + (1 - p_up) * r_minus


def example_f(N=10):
    """中间奖励的例子（不凹，有两个峰）；两端的奖励 R(-N) = 1，R(N) = 4。"""
    i = np.arange(-N, N + 1)
    f = 2.0 + 1.6 * np.exp(-((i + 4) / 2.2) ** 2) + 3.0 * np.exp(-((i - 3) / 1.6) ** 2) - 0.03 * i
    f[0], f[-1] = 1.0, 4.0
    return i, f


def value_iteration(f, tol=1e-13, max_iter=200_000):
    """V(i) = max(f(i), (V(i-1) + V(i+1)) / 2)，两端 V = f。从 V = f 开始迭代到不动点。"""
    V = f.copy()
    for it in range(max_iter):
        cont = 0.5 * (V[:-2] + V[2:])
        newV = V.copy()
        newV[1:-1] = np.maximum(f[1:-1], cont)
        if np.max(np.abs(newV - V)) < tol:
            return newV, it
        V = newV
    return V, max_iter


def concave_majorant(x, f):
    """最小的凹上界：点集 (x, f) 的上凸包，在格点上线性插值。"""
    hull = []
    for p in zip(x, f):
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) >= 0:   # 中间点在弦下方或弦上，删掉
                hull.pop()
            else:
                break
        hull.append(p)
    hx, hy = zip(*hull)
    return np.interp(x, hx, hy), np.array(hx)


def simulate_policy(f, start_idx, stop_set, trials=200_000, seed=1):
    """按“到了停止集就停”的规则模拟，返回平均收益和平均步数。"""
    rng = np.random.default_rng(seed)
    pos = np.full(trials, start_idx); steps = np.zeros(trials, dtype=int)
    alive = ~stop_set[pos]
    while alive.any():
        pos[alive] += rng.choice((-1, 1), alive.sum())
        steps[alive] += 1
        alive = ~stop_set[pos]
    return float(f[pos].mean()), float(steps.mean()), float(f[pos].std() / np.sqrt(trials))
