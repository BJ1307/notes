"""花钱重来三题（第 225 题）：宝箱 U[0, 20] 换一次 5 美元；老虎机 1–12 重转 3 美元（以及涨价版）；工作报价 U[60k, 160k] 再找 8k。
纸笔结论：只能换一次、第二个必须接受时，手里的 x < E[X] − 费用 就换。可以无限次时，接受门槛 c 满足
“再来一次的期望增量 = 费用”：E[(X − c)⁺] = 费用；游戏价值 V = c + 费用（第一次不收费）。
宝箱：换一次门槛 5、价值 10.625；无限次门槛 20 − √200 ≈ 5.86、价值 ≈ 10.86。
老虎机：门槛 4（4 本身无所谓）、价值 7；前两次 3 美元、之后 5 美元：前两次 1–3 重转，之后只有 1 重转，价值 ≈ 6.97。
工作：换一次门槛 102k、价值 118.82k；无限次门槛 120k、价值 128k。代码只用来核对。"""
from fractions import Fraction as F
from math import sqrt


def one_switch(lo, hi, cost):
    """连续均匀 U[lo, hi]，只能换一次：门槛 t = E[X] − cost，价值 E[max(X, t)]。"""
    t = (lo + hi) / 2 - cost
    t = min(max(t, lo), hi)
    v = ((t - lo) * t + (hi * hi - t * t) / 2) / (hi - lo)
    return t, v


def unlimited(lo, hi, cost):
    """无限次：(hi − c)²/(2(hi − lo)) = cost，c = hi − √(2·cost·(hi − lo))，价值 V = c + cost。"""
    c = hi - sqrt(2 * cost * (hi - lo))
    return c, c + cost


def slot_value(cost, faces=12):
    """1..faces 均匀，重转费 cost（不变）：V = E[max(X, V − cost)]，返回 (V, 门槛 c = V − cost)。
    猜门槛落在 [k, k + 1]：小于 c 的点数是 1..k，V = (k·c + Σ_{x>k} x)/faces，c = V − cost ⇒ c = (Σ_{x>k} x − faces·cost)/(faces − k)。"""
    for k in range(0, faces):
        S = sum(range(k + 1, faces + 1))
        c = F(S - faces * cost, faces - k)
        if k <= c <= k + 1:
            return c + cost, c
    raise ValueError("no fixed point")


def slot_escalating(costs=(3, 3), later=5, faces=12):
    """前几次重转费 costs，之后每次 later。U_k = 已经重转了 k 次时，刚转出来（还没决定）的价值。返回 [(第几次决定, 门槛, 价值)]。"""
    U_inf, _ = slot_value(later, faces)
    U = U_inf
    out = []
    for k in range(len(costs) - 1, -1, -1):
        c = U - costs[k]                               # 这次不要、付 costs[k] 重转能得到的
        U = sum(max(F(x), c) for x in range(1, faces + 1)) / faces
        out.append((k, c, U))
    return list(reversed(out)), U_inf


# ---------- 拓展 ----------

def m_switches(lo, hi, cost, m):
    """拓展 1：最多换 m 次（最后一个必须接受）。V_0 = E[X]，V_j = E[max(X, V_{j−1} − cost)]。返回 [(门槛, 价值)]，j = 1..m。"""
    lo, hi, cost = F(lo), F(hi), F(cost)
    V = (lo + hi) / 2
    out = []
    for _ in range(m):
        t = min(max(V - cost, lo), hi)
        V = ((t - lo) * t + (hi * hi - t * t) / 2) / (hi - lo)
        out.append((t, V))
    return out


def exp_threshold(mean, cost):
    """拓展 2：X 服从均值 mean 的指数分布：E[(X − c)⁺] = mean·e^(−c/mean) = cost，c = mean·ln(mean/cost)。"""
    from math import log
    c = mean * log(mean / cost)
    return c, c + cost


def simulate_policy(sampler, cost, c, trials=200000, seed=6):
    """拓展 2 的模拟：低于门槛 c 就付钱重来；返回平均净收益。"""
    import numpy as np
    rng = np.random.default_rng(seed)
    tot = 0.0
    x = sampler(rng, trials)
    paid = np.zeros(trials)
    todo = x < c
    while todo.any():
        n = int(todo.sum())
        paid[todo] += cost
        x[todo] = sampler(rng, n)
        todo = x < c
    return float((x - paid).mean())
