"""抛硬币直到第一次反面，每个正面付 a 美元；可以重玩。只用来核对页面里的手算。"""
from fractions import Fraction as F
import random


def p_heads(j):
    """恰好 j 个正面（然后一个反面）的概率。"""
    return F(1, 2 ** (j + 1))


def ev_once(a=5):
    """E[X] = Σ j/2^{j+1} = 1，所以期望 a。返回精确值和截断求和的核对。"""
    return F(a), float(sum(a * j * p_heads(j) for j in range(200)))


def ev_one_free_replay(a=5):
    """看完第一局可以作废、免费再玩一次：保留当且仅当收入 ≥ 第二局的期望 a。E[max(aX, a)] = a(1 + 1/2)。"""
    return F(3 * a, 2), float(sum(max(a * j, a) * p_heads(j) for j in range(200)))


def ev_threshold(m, a=5, cost=1):
    """无限次重玩、每次重玩付 cost：至少 m 个正面就收下，否则付钱重玩。精确值 a(m + 1) − cost(2^m − 1)。"""
    return a * (m + 1) - cost * (2 ** m - 1)


def best_threshold(a=5, cost=1):
    vals = {m: ev_threshold(m, a, cost) for m in range(0, 40)}
    m = max(vals, key=vals.get)
    return m, vals[m]


def value_iteration(a=5, cost=1, iters=20000):
    """不假设门槛形式：V = E[max(a X, V − cost)]，迭代求不动点（核对门槛规则就是最优）。"""
    V = 0.0
    for _ in range(iters):
        V = sum(max(a * j, V - cost) * 0.5 ** (j + 1) for j in range(200))
    return V


def simulate(m, a=5, cost=1, games=200000, seed=0):
    rng = random.Random(seed)
    tot = 0
    for _ in range(games):
        paid = 0
        while True:
            j = 0
            while rng.random() < 0.5:
                j += 1
            if j >= m:
                tot += a * j - paid
                break
            paid += cost
    return tot / games


def free_replays(k, a=5):
    """可以免费重玩 k 次（最后一局必须收）：V_0 = a，V_{i+1} = E[max(aX, V_i)]。返回 [V_0, ..., V_k]（精确分数）。"""
    vals = [F(a)]
    for _ in range(k):
        v = vals[-1]
        m = 0
        while a * m < v:              # 收下当且仅当 aX ≥ v，门槛 m 是满足 a m ≥ v 的最小整数
            m += 1
        tail = F(1, 2 ** m)           # P(X ≥ m)
        vals.append((1 - tail) * v + tail * a * (m + 1))
    return vals


def reservation_check(r, a=5):
    """保留价 r 处“再玩一局的期望改善” E[(aX − r)^+]，精确分数。最优时等于重玩费。"""
    return sum((a * j - r) * p_heads(j) for j in range(0, 400) if a * j > r)
