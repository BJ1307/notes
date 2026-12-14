"""面数递减的骰子（第 195 题）：先掷 100 面骰子；可以拿走点数结束，也可以放弃点数、面数减 K 再掷。
纸笔结论：从最后一颗往前倒推，每一颗的门槛 = 后面那一局的价值。K = 20 时门槛 48、35、22、11、任意，期望约 61.60。
K = 5 时期望约 75.67；第一次掷出 70 要重掷（后面还值 71.45）。小 K 的近似：v ≈ N − √(2KN) + 3K/2 + 1/2。
代码只用来核对。"""
from fractions import Fraction as F
from math import sqrt


def backward(start=100, K=20):
    """返回 [(面数 n, 门槛 t, 从这颗开始的价值 V)]，从第一颗到最后一颗。门槛 t：点数 ≥ t 就拿走。"""
    faces = list(range(start, 0, -K))
    out = []
    v = F(0)                                         # 最后一颗之后什么都没有：价值 0
    for n in reversed(faces):
        c = v                                        # 不拿走时得到的：后面一局的价值
        t = min((x for x in range(1, n + 1) if x >= c), default=n + 1)
        v = F(sum(max(F(x), c) for x in range(1, n + 1)), n)
        out.append((n, t, v))
    return list(reversed(out))


def value(start=100, K=20):
    return backward(start, K)[0][2]


def continuous(start=100, K=20):
    """连续近似：点数在 [0, n] 上均匀，v = (n² + c²)/(2n)。"""
    v = 0.0
    for n in reversed(range(start, 0, -K)):
        v = (n * n + min(v, n) ** 2) / (2 * n)
    return v


def approx(N=100, K=5):
    """小 K 的近似公式（第 5 节推导）：N − √(2KN) + 3K/2 + 1/2（最后的 1/2 来自点数是 1 到 n 的整数）。"""
    return N - sqrt(2 * K * N) + 1.5 * K + 0.5


# ---------- 拓展 ----------

def backward_faces(faces, cost=0):
    """一般的面数序列 faces（依次掷），每次重掷付 cost。返回 [(面数, 门槛, 价值)]，从第一颗到最后一颗。"""
    out = []
    v = None
    for n in reversed(faces):
        if v is None:
            c = None                                     # 最后一颗：只能拿走
            val = F(n + 1, 2)
            t = 1
        else:
            c = v - cost                                 # 重掷：后面一局的价值减去费用
            t = min((x for x in range(1, n + 1) if x >= c), default=n + 1)
            val = F(sum(max(F(x), c) for x in range(1, n + 1)), n)
        v = val
        out.append((n, t, val))
    return list(reversed(out))
