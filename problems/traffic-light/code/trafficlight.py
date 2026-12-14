"""转过街角看到红灯还是绿灯（第 222 题）：绿灯 G = 3 分钟、红灯 R = 1 分钟循环，你在随机时刻转过街角，d = 0.5 分钟后到路口。
纸笔结论：看到绿灯，只有在绿灯最后 d 分钟里转弯才会遇到红灯：P(停) = d/G = 1/6；看到红灯，只有在红灯前 R − d 分钟里转弯才会停：
P(停) = (R − d)/R = 1/2。想少停车就希望看到绿灯。平均等待：绿灯 (d/G)(R − d/2) = 1/8 分钟，红灯 (R − d)²/(2R) = 1/8 分钟，一样，都是 7.5 秒。
代码只用来核对。"""
from fractions import Fraction as F
import random

G, R, D = F(3), F(1), F(1, 2)


def stop_prob(color, g=G, r=R, d=D):
    return d / g if color == "green" else (r - d) / r


def mean_wait(color, g=G, r=R, d=D):
    """看到某种颜色以后的平均等待（分钟，包括不用等的情况）。"""
    if color == "green":
        return d / g * (r - d / 2)                  # 停的话等 R − d 到 R 之间，平均 R − d/2
    return (r - d) ** 2 / (2 * r)                   # 停的话等 0 到 R − d 之间，平均 (R − d)/2


def simulate(trials=400000, seed=1, g=3.0, r=1.0, d=0.5):
    rng = random.Random(seed)
    out = {"green": [0, 0, 0.0], "red": [0, 0, 0.0]}  # 次数、停的次数、等待总和
    for _ in range(trials):
        t = rng.uniform(0, g + r)                    # 转弯时刻；[0, g) 绿，[g, g+r) 红
        color = "green" if t < g else "red"
        a = (t + d) % (g + r)                        # 到路口时在周期里的位置
        wait = (g + r - a) if a >= g else 0.0
        o = out[color]; o[0] += 1; o[1] += wait > 0; o[2] += wait
    return {c: (o[1] / o[0], o[2] / o[0]) for c, o in out.items()}


# ---------- 拓展 ----------

def equal_wait_d(g=G, r=R):
    """拓展 1：两种颜色的平均等待相等的路上时间 d（0 < d ≤ R）：d = R(1 − √(R/(G + R)))。"""
    return float(r) * (1 - (float(r) / float(g + r)) ** 0.5)


def exact_by_d(color, d, g=3.0, r=1.0, n=200000):
    """拓展 2：任意路上时间 d（可以大于一个周期的一部分），看到某种颜色时停的概率和平均等待。
    用转弯时刻的细格点（中点法）积分。"""
    import numpy as np
    c = g + r
    if color == "green":
        t = (np.arange(n) + 0.5) / n * g
    else:
        t = g + (np.arange(n) + 0.5) / n * r
    a = (t + d) % c
    wait = np.where(a >= g, c - a, 0.0)
    return float(np.mean(wait > 0)), float(np.mean(wait))


def stop_prob_by_d(color, d, g=G, r=R):
    """拓展 2 的手算公式：看到绿灯时，转弯时刻 t 在 [0, g) 均匀，停 ⇔ (t + d) mod (g + r) 落在红灯 [g, g + r)。
    等价于 t 落在红灯区间往回平移 d 以后和 [0, g) 的交集。"""
    g, r, d = float(g), float(r), float(d)
    c = g + r
    lo, hi = (0.0, g) if color == "green" else (g, c)
    tot = 0.0
    for k in range(-2, 3):                            # 红灯区间往回平移 d，再考虑周期的若干个拷贝
        a, b = g - d + k * c, c - d + k * c
        tot += max(0.0, min(b, hi) - max(a, lo))
    return tot / (hi - lo)
