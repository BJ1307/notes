"""掷骰子：1 到 5 把点数的平方加进分数，6 清零结束；随时可以停。只用来核对页面里的手算。"""
from fractions import Fraction as F


def value_with_threshold(t, top=None):
    """分数 ≥ t 就停：从 0 分开始的期望（精确分数）。"""
    top = top or t + 25
    V = {}
    for s in range(top, -1, -1):
        if s >= t:
            V[s] = F(s)
        else:
            V[s] = sum(V[s + k * k] for k in range(1, 6)) / 6
    return V


def optimal(limit=300):
    """不假设门槛形式：V(s) = max(s, 平均 V(s + k²))，从高分往下倒推。返回 V(0) 和最小的“停”分数。"""
    V = [0.0] * (limit + 30)
    for s in range(limit + 29, -1, -1):
        if s >= limit:
            V[s] = s
        else:
            V[s] = max(s, sum(V[s + k * k] for k in range(1, 6)) / 6)
    stops = [s for s in range(limit) if V[s] == s and s > 0]
    return V[0], stops[0]


def reach_stats(t=55):
    """门槛 t：到达（不清零）的概率、到达时的平均分数、平均掷几次（精确分数）。"""
    P, M, N = {}, {}, {}          # P(s)：到达概率；M(s)：E[停时分数; 到达]；N(s)：平均掷的次数
    for s in range(t + 25, -1, -1):
        if s >= t:
            P[s], M[s], N[s] = F(1), F(s), F(0)
        else:
            P[s] = sum(P[s + k * k] for k in range(1, 6)) / 6
            M[s] = sum(M[s + k * k] for k in range(1, 6)) / 6
            N[s] = 1 + sum(N[s + k * k] for k in range(1, 6)) / 6
    return P[0], M[0] / P[0], N[0]


def reset_values(c, limit=400, iters=4000):
    """变体：掷到 6 只把分数清零、游戏继续；每掷一次付 c。值迭代，返回 V(0..limit−1)（不假设门槛形式）。"""
    V = [float(s) for s in range(limit + 30)]
    for _ in range(iters):
        V0 = V[0]
        new = V[:]
        for s in range(limit - 1, -1, -1):
            cont = -c + (sum(V[s + k * k] for k in range(1, 6)) + V0) / 6
            new[s] = max(s, cont)
        done = max(abs(a - b) for a, b in zip(new, V)) < 1e-12
        V = new
        if done:
            break
    return V[:limit]


def reset_game(c, limit=400):
    """返回 V(0) 和最优门槛（最小的“停”分数）。"""
    V = reset_values(c, limit)
    stop = next(s for s in range(1, limit) if V[s] == s)
    return V[0], stop
