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
