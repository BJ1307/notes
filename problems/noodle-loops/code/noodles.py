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


# ---------- 拓展 ----------

def one_loop_prob(n=50):
    """最后只有一个大圈：每一步都不能提前成圈（最后一步必然成圈）。"""
    p = F(1)
    for k in range(2, n + 1):
        p *= F(2 * k - 2, 2 * k - 1)
    return p


def _dfact(m):
    """双阶乘 m!! = m(m − 2)(m − 4)…，约定 (−1)!! = 1。"""
    r = 1
    while m > 1:
        r *= m
        m -= 2
    return r


def loops_of_size(n, L):
    """拓展 1：恰好由 L 根面条组成的圈的期望个数。
    最后的配对是 2n 个端点的均匀随机完美匹配（共 (2n − 1)!! 种）。挑哪 L 根：C(n, L)；
    把它们排成一个圈：(L − 1)!/2 种圈序 × 每根 2 种朝向、整体翻转算同一个……合起来是 (L − 1)! 2^(L − 1) 种配对；
    剩下 2(n − L) 个端点随便配：(2n − 2L − 1)!! 种。"""
    from math import comb, factorial
    return F(comb(n, L) * factorial(L - 1) * 2 ** (L - 1) * _dfact(2 * n - 2 * L - 1), _dfact(2 * n - 1))


def loop_sizes_sim(n=50, trials=20000, seed=2):
    """拓展 1 的模拟：随机完美匹配后数每个圈有几根面条，返回 {L: 平均个数}。"""
    rng = random.Random(seed)
    from collections import Counter
    cnt = Counter()
    for _ in range(trials):
        ends = list(range(2 * n))
        rng.shuffle(ends)
        mate = {}
        for i in range(0, 2 * n, 2):
            mate[ends[i]], mate[ends[i + 1]] = ends[i + 1], ends[i]
        seen = [False] * n
        for s in range(n):
            if seen[s]:
                continue
            size, e = 0, 2 * s
            while True:                              # 沿着面条走：端点 e → 同一根的另一端 → 它的搭档
                seen[e // 2] = True
                size += 1
                f = mate[e ^ 1]
                if f // 2 == s and f == 2 * s:
                    break
                e = f
            cnt[size] += 1
    return {L: c / trials for L, c in sorted(cnt.items())}
