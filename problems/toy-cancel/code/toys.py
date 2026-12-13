"""成对抵消的收集：n 种玩具等可能。抽到没有的就留下，抽到已有的就和旧的一起抵消（这一种变成 0 个）。

只要看“手里有几种” k：抽到已有的那 k 种之一（概率 k/n）→ k − 1；抽到没有的（概率 (n − k)/n）→ k + 1。
这就是 Ehrenfest 罐子模型（也等价于 n 维超立方体上的随机游走：每种玩具的奇偶性是一个坐标）。
"""
from fractions import Fraction as F
from math import comb
import random


def step_up_times(n):
    """h_k = 从“有 k 种”第一次到“有 k + 1 种”的期望抽数（精确分数），k = 0..n−1。

    第一步：向上（概率 (n−k)/n）就结束；向下（概率 k/n）就得先回到 k（期望 h_{k−1}），再重新来（期望 h_k）：
        h_k = 1 + (k/n)(h_{k−1} + h_k)  ⇒  h_k = (n + k h_{k−1}) / (n − k)，h_0 = 1。
    """
    h, out = F(0), []
    for k in range(n):
        h = F(n + k * h, n - k)
        out.append(h)
    return out


def step_up_closed(n, k):
    """闭式：h_k = (C(n,0) + … + C(n,k)) / C(n−1,k)。"""
    return F(sum(comb(n, j) for j in range(k + 1)), comb(n - 1, k))


def total_time(n):
    """从空到第一次集齐 n 种的期望抽数 T_n = Σ h_k（精确）。"""
    return sum(step_up_times(n))


def total_time_const_space(n):
    """同样的值，只用两个变量（h 和累计和）——常数额外空间。"""
    h = 0.0
    tot = 0.0
    for k in range(n):
        h = (n + k * h) / (n - k)
        tot += h
    return tot


def hitting_system(n):
    """第 5 问的原始递推：E_k = 1 + (k/n) E_{k−1} + ((n−k)/n) E_{k+1}，E_n = 0。用追赶法（三对角）精确解，返回 E_0..E_n。"""
    # 未知数 E_0..E_{n-1}；方程 k：−(k/n) E_{k−1} + E_k − ((n−k)/n) E_{k+1} = 1
    a = [F(-k, n) for k in range(n)]          # 下对角
    b = [F(1)] * n                             # 主对角
    c = [F(-(n - k), n) for k in range(n)]     # 上对角（k = n−1 时乘的是 E_n = 0）
    d = [F(1)] * n
    for k in range(1, n):                      # 消元
        w = a[k] / b[k - 1]
        b[k] -= w * c[k - 1]
        d[k] -= w * d[k - 1]
    E = [F(0)] * (n + 1)
    E[n - 1] = d[n - 1] / b[n - 1]
    for k in range(n - 2, -1, -1):
        E[k] = (d[k] - c[k] * E[k + 1]) / b[k]
    return E


def return_prob(n):
    """第一次抽完（有 1 种）以后，在集齐之前先回到空的概率。

    生灭链的赌徒破产公式：ρ_k = Π_{j=1}^{k} (j/n)/((n−j)/n) = 1/C(n−1,k)，
    P(先到 n) = 1 / Σ_{k=0}^{n−1} ρ_k，P(先回 0) = 1 − 它。
    """
    s = sum(F(1, comb(n - 1, k)) for k in range(n))
    return 1 - 1 / s


def distribution(n, t):
    """抽 t 次以后“有几种”的精确分布（不管中途是否集齐，一直抽）。"""
    p = [F(0)] * (n + 1)
    p[0] = F(1)
    for _ in range(t):
        q = [F(0)] * (n + 1)
        for k, x in enumerate(p):
            if x:
                if k > 0:
                    q[k - 1] += x * F(k, n)
                if k < n:
                    q[k + 1] += x * F(n - k, n)
        p = q
    return p


def mean_after(n, t):
    """E[有几种] = (n/2)(1 − (1 − 2/n)^t)：每一种被抽到奇数次的概率是 (1 − (1 − 2/n)^t)/2。"""
    return F(n, 2) * (1 - (1 - F(2, n)) ** t)


def stationary(n):
    """平稳分布：Binomial(n, 1/2)。"""
    return [F(comb(n, k), 2 ** n) for k in range(n + 1)]


def simulate_collect(n, games=100_000, seed=0):
    """真的抽：平均几次集齐；以及第一次抽完以后先回到空的比例。"""
    rng = random.Random(seed)
    tot, back = 0, 0
    for _ in range(games):
        have = [False] * n
        k, t, seen_empty = 0, 0, False
        while k < n:
            i = rng.randrange(n)
            have[i] = not have[i]
            k += 1 if have[i] else -1
            t += 1
            if k == 0 and t > 1:
                seen_empty = True
        tot += t
        back += seen_empty
    return tot / games, back / games
