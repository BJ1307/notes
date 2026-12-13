"""面条打结（第 211 题）：n 根面条、2n 个端点，每次随机挑两个还没打结的端点系在一起，直到端点用完。
纸笔结论：还剩 k 根“面条”（连成的串也算一根）时，随机挑一个端点，另一个端点有 2k − 1 种选法，
只有 1 种是它自己的另一端，这时成一个圈。所以圈数 = Σ 独立的 Bernoulli(1/(2k − 1))，
期望 Σ_{k=1}^{n} 1/(2k − 1)，n = 50 时约 2.94（≈ ½ ln n + ln 2 + γ/2）。代码只用来核对。"""
from fractions import Fraction as F
from math import log
import random

EULER = 0.5772156649015329


def expected_loops(n=50):
    return sum(F(1, 2 * k - 1) for k in range(1, n + 1))


def variance_loops(n=50):
    return sum(F(1, 2 * k - 1) * (1 - F(1, 2 * k - 1)) for k in range(1, n + 1))


def approx(n=50):
    return 0.5 * log(n) + log(2) + EULER / 2


def distribution(n=50):
    """圈数的精确分布：独立伯努利之和的卷积。返回列表 p[j] = P(j 个圈)。"""
    p = [1.0]
    for k in range(1, n + 1):
        q = 1 / (2 * k - 1)
        new = [0.0] * (len(p) + 1)
        for j, x in enumerate(p):
            new[j] += x * (1 - q)
            new[j + 1] += x * q
        p = new
    return p


def simulate(n=50, trials=20000, seed=1):
    """真的打结：并查集记录每个端点属于哪一串，系上同一串的两端就成一个圈。"""
    rng = random.Random(seed)
    tot = 0
    for _ in range(trials):
        other = {}                                   # 每个自由端点 → 它所在串的另一个自由端点
        for i in range(n):
            other[2 * i] = 2 * i + 1
            other[2 * i + 1] = 2 * i
        free = list(range(2 * n))
        loops = 0
        while free:
            a, b = rng.sample(free, 2)
            free.remove(a); free.remove(b)
            if other[a] == b:
                loops += 1                          # 系上自己的另一端：成圈
            else:
                oa, ob = other[a], other[b]         # 两串连成一串：新的两端是 oa 和 ob
                other[oa], other[ob] = ob, oa
        tot += loops
    return tot / trials
