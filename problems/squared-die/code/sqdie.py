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
