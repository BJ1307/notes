"""秘书问题：最大化选到最大值的概率；以及选中的数按绝对名次付钱（最大的付 N）时最大化期望。只用来核对页面里的手算。"""
from fractions import Fraction as F
from math import log, e
import random


def success(N, k):
    """先放过前 k 个，之后接受第一个创新高的数：选到最大值的概率（精确）。"""
    if k == 0:
        return F(1, N)
    return F(k, N) * sum(F(1, i - 1) for i in range(k + 1, N + 1))


def best_k(N):
    vals = [success(N, k) for k in range(N)]
    m = max(vals)
    return vals.index(m), m


def harmonic(n):
    return sum(1.0 / i for i in range(1, n + 1))


def success_float(N, k):
    return k / N * (harmonic(N - 1) - harmonic(k - 1))


def rank_dp(N):
    """按绝对名次付钱（1 最小、N 最大）的最优停止。

    第 i 个数在前 i 个里排第 j 大（j = 1 是目前最大），它的期望绝对名次是 (N + 1)(1 − j/(i + 1))。
    返回 (最优期望, 每个时刻 i 接受的门槛 j_i：目前排前 j_i 大就接受)。
    """
    cont = F(N + 1, 2)                 # 第 N 个必须接受：期望 (N + 1)/2
    thresholds = [N]
    for i in range(N - 1, 0, -1):
        vals = [F(N + 1) * (1 - F(j, i + 1)) for j in range(1, i + 1)]
        th = sum(v >= cont for v in vals)     # 值不比继续差就接受
        new = (sum(max(v, cont) for v in vals)) / i
        thresholds.append(th)
        cont = new
    thresholds.reverse()
    return cont, thresholds


def classical_expected_rank(N, k):
    """用经典规则（放过前 k 个、接受第一个新高，否则拿最后一个）时的期望名次（1 最小、N 最大）。"""
    tot = F(0)
    # 第 i 个（i > k）是前 i 个里的最大值、且前 i − 1 个里的最大值在前 k 个里：概率 k/(i(i − 1))
    for i in range(k + 1, N + 1):
        p = F(k, i * (i - 1))
        tot += p * F(N + 1) * (1 - F(1, i + 1))
    # 没有接受任何人：前 N 个的最大值在前 k 个里，概率 k/N，拿最后一个，期望 (N + 1)/2
    tot += F(k, N) * F(N + 1, 2)
    return tot


def simulate_rank_rule(N, thresholds, games=20000, seed=0):
    rng = random.Random(seed)
    tot = 0
    for _ in range(games):
        perm = list(range(1, N + 1))
        rng.shuffle(perm)
        seen = []
        for i, v in enumerate(perm, 1):
            seen.append(v)
            j = sum(x >= v for x in seen)       # 目前排第几大
            if i == N or j <= thresholds[i - 1]:
                tot += v
                break
    return tot / games


def rank_dp_float(N):
    """rank_dp 的浮点版本（大 N 用）。返回 (最优期望, 门槛列表)。"""
    cont = (N + 1) / 2
    th = [N]
    for i in range(N - 1, 0, -1):
        # 接受的条件：(N + 1)(1 − j/(i + 1)) ≥ cont，即 j ≤ (i + 1)(1 − cont/(N + 1))
        J = int((i + 1) * (1 - cont / (N + 1)) + 1e-12)
        J = max(0, min(J, i))
        acc = sum((N + 1) * (1 - j / (i + 1)) for j in range(1, J + 1))
        cont = (acc + (i - J) * cont) / i
        th.append(J)
    th.reverse()
    return cont, th


def classical_expected_rank_float(N, k):
    tot = sum(k / (i * (i - 1)) * (N + 1) * (1 - 1 / (i + 1)) for i in range(k + 1, N + 1))
    return tot + k / N * (N + 1) / 2
