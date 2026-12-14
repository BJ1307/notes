"""第 99 题：抽一个数，拿走还是重抽；重抽更大就继续选，更小就结束。最优停止。

三种“结束时得到什么”的规则：
  "zero"：抽小了，得 0（原来的数也没了）——默认的理解
  "new" ：抽小了，只能拿走这个更小的新数
  "keep"：抽小了，还能拿走原来的数（那就永远应该重抽）
“不比原来大”都算“更小”（离散分布的平局按结束处理）。
"""
from math import e, exp, sqrt

import numpy as np
from scipy import optimize, stats

# ---------- 均匀分布 U(0, 1) 的闭式解 ----------

T_ZERO = sqrt(2) - 1                       # 抽小得 0：x = (1 − x²)/2 的正根
T_NEW = 0.5                                # 抽小得新数：门槛就是均值


def value_threshold_zero(t):
    """规则 zero、门槛策略 t（x ≥ t 就拿）时整局的期望 = (1 − t²) e^t / 2。"""
    return (1 - t * t) * exp(t) / 2


def value_threshold_new(t):
    """规则 new、门槛策略 t 时整局的期望 = (3/2 − t) e^t − 1。"""
    return (1.5 - t) * exp(t) - 1


def V_zero(x, t=T_ZERO):
    """规则 zero 下手里是 x 时，按门槛 t 玩下去的期望。x < t 时 = (1 − t²)/2 · e^{t−x}。"""
    x = np.asarray(x, float)
    return np.where(x >= t, x, (1 - t * t) / 2 * np.exp(t - x))


def V_new(x, t=T_NEW):
    """规则 new 下手里是 x 时的期望。x < t 时 = x − 1 + (3/2 − t) e^{t−x}。"""
    x = np.asarray(x, float)
    return np.where(x >= t, x, x - 1 + (1.5 - t) * np.exp(t - x))


def closed_forms():
    t = T_ZERO
    return {
        "zero": dict(threshold=t, value=t * exp(t), p_take=(1 - t) * exp(t), draws=exp(t)),
        "new": dict(threshold=0.5, value=sqrt(e) - 1, p_take=0.5 * exp(0.5), draws=exp(0.5)),
        "keep": dict(threshold=None, value=e - 2, draws=e),
    }


# ---------- 一般分布：离散化以后做动态规划 ----------


def grid_dp(xs, ps, rule="zero", cost=0.0, rounds=None, tol=1e-13):
    """xs 从小到大，ps 是概率。返回 (V, C)：V[i] 是手里是 xs[i] 时的最优期望，C[i] 是此时重抽的期望。
    rounds=None 表示可以无限次重抽；否则是剩下的重抽次数（返回 rounds 次时的 V、C）。"""
    xs, ps = np.asarray(xs, float), np.asarray(ps, float)
    n = len(xs)
    # 抽小（不比 x 大）时的收益
    tail_end = np.zeros(n)
    if rule == "new":
        tail_end = np.cumsum(ps * xs)             # Σ_{y ≤ x} y p(y)
    elif rule == "keep":
        tail_end = np.cumsum(ps) * xs             # P(Y ≤ x) · x
    V = xs.copy()                                  # 不能再重抽时只能拿走
    it = 0
    while True:
        # 抽大（严格大于 x）时继续：Σ_{y > x} V(y) p(y)
        up = np.r_[np.cumsum((ps * V)[::-1])[::-1][1:], 0.0]
        C = tail_end + up - cost
        Vn = np.maximum(xs, C)
        it += 1
        done = (rounds is not None and it >= rounds) or (rounds is None and np.max(np.abs(Vn - V)) < tol)
        V = Vn
        if done or it > 100000:
            return V, C


def game_value(xs, ps, V):
    """开局：先抽一个数（这一次不会“抽小”），再按 V 玩下去。"""
    return float(np.sum(np.asarray(ps) * V))


def threshold_from(xs, V, C):
    take = np.asarray(xs)[np.asarray(xs) >= C - 1e-12]
    return float(take.min()) if len(take) else None


def uniform_grid(m=20000):
    xs = (np.arange(m) + 0.5) / m
    return xs, np.full(m, 1.0 / m)


def dist_grid(dist, m=20000, lo=1e-6, hi=1 - 1e-6):
    q = np.linspace(lo, hi, m)
    xs = dist.ppf(q)
    return xs, np.full(m, 1.0 / m)


def dice(faces=6):
    xs = np.arange(1, faces + 1, dtype=float)
    return xs, np.full(faces, 1.0 / faces)


# ---------- 一般分布的门槛方程 ----------


def threshold_zero(dist):
    """规则 zero：x = E[Y·1{Y > x}]（拿走 x 和“再抽一次就拿”一样好）。"""
    f = lambda x: x - dist.expect(lambda y: y, lb=x)
    return optimize.brentq(f, dist.ppf(1e-9), dist.ppf(1 - 1e-9))


# ---------- 模拟 ----------


def simulate(rule, t, n=200_000, seed=0, sampler=None):
    """按门槛 t 玩 n 局（x ≥ t 就拿走）。返回收益、是否“抽小结束”、抽了几次。"""
    rng = np.random.default_rng(seed)
    draw = sampler or (lambda k: rng.random(k))
    x = draw(n)
    pay = np.zeros(n); busted = np.zeros(n, bool); draws = np.ones(n, int)
    alive = np.ones(n, bool)
    while alive.any():
        idx = np.flatnonzero(alive)
        take = x[idx] >= t
        pay[idx[take]] = x[idx[take]]
        alive[idx[take]] = False
        idx = idx[~take]
        if len(idx) == 0:
            break
        y = draw(len(idx)); draws[idx] += 1
        up = y > x[idx]
        down = idx[~up]
        if rule == "zero":
            pay[down] = 0.0
        elif rule == "new":
            pay[down] = y[~up]
        else:
            pay[down] = x[down]
        busted[down] = True
        alive[down] = False
        x[idx[up]] = y[up]
    return pay, busted, draws


def naive_strategies():
    """U(0,1) 上几种简单玩法的期望（规则 zero）。"""
    return {
        "第一次就拿": 0.5,
        "无论如何重抽一次再拿": 1 / 3,
        "门槛 0.5": value_threshold_zero(0.5),
        "门槛 √2 − 1（最优）": value_threshold_zero(T_ZERO),
        "门槛 0.7": value_threshold_zero(0.7),
    }


def cost_threshold_uniform(c):
    """规则 zero、每次重抽付 c：x = (1 − x²)/2 − c → x* = √(2 − 2c) − 1。"""
    return sqrt(2 - 2 * c) - 1


# ---------- 拓展 ----------

def prob_objective(n=200_000, seed=3):
    """拓展 1：规则 zero，目标改成“收益不低于 0.5 的概率”。比较门槛 0.5 和期望最优的门槛 √2 − 1：
    返回 {门槛: (P(收益 ≥ 0.5)，期望收益)}，都来自模拟。"""
    out = {}
    for t in (0.5, T_ZERO):
        pay, _, _ = simulate("zero", t, n=n, seed=seed)
        out[t] = (float(np.mean(pay >= 0.5)), float(pay.mean()))
    return out


def tail_thresholds(sigmas=(0.25, 0.5, 1.0, 1.5, 2.0)):
    """拓展 2：均值都是 1 的几种分布，规则 zero 的门槛 x* 和“门槛以下部分对均值的贡献” E[Y·1{Y ≤ x*}]。
    门槛方程可以写成 x* = 1 − E[Y·1{Y ≤ x*}]。"""
    from math import exp
    dists = [("均匀 U(0, 2)", stats.uniform(0, 2)), ("指数（均值 1）", stats.expon())]
    dists += [(f"对数正态，σ = {s}", stats.lognorm(s=s, scale=exp(-s * s / 2))) for s in sigmas]
    out = []
    for name, d in dists:
        x = threshold_zero(d)
        below = d.expect(lambda y: y, ub=x)
        out.append((name, float(x), float(below), float(d.cdf(x))))
    return out
