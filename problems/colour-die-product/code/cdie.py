"""三色骰子掷 21 次：红、蓝、绿的个数 a、b、c，对 X = abc / 10 做市。

本文件是全页的“标准答案”：精确分布、矩、条件期望、四个强制成交的 market 怎么报、模拟结果。
"""
from fractions import Fraction as Fr
from math import comb, factorial, sqrt
import random

N = 21                      # 掷几次
SCALE = 10                  # 乘积除以 10
WIDTHS = [8, 4, 2, 8]       # 笔记里的 80、40、20、80 wide（按乘积本身的单位），除以 10 以后


def falling(n, k):
    """下降阶乘 n (n-1) ... (n-k+1)。"""
    out = 1
    for i in range(k):
        out *= n - i
    return out


def multinomial_pmf(n=N, p=(Fr(1, 3),) * 3):
    """所有 (a, b, c) 和它们的概率（精确分数）。"""
    pa, pb, pc = p
    out = {}
    for a in range(n + 1):
        for b in range(n + 1 - a):
            c = n - a - b
            coef = factorial(n) // (factorial(a) * factorial(b) * factorial(c))
            out[(a, b, c)] = coef * pa ** a * pb ** b * pc ** c
    return out


def product_pmf(n=N):
    """乘积 abc 的分布：{abc: 概率}。"""
    out = {}
    for (a, b, c), pr in multinomial_pmf(n).items():
        out[a * b * c] = out.get(a * b * c, 0) + pr
    return dict(sorted(out.items()))


def mean_exact(n=N):
    """E[abc] = n(n-1)(n-2) / 27：数“一个红、一个蓝、一个绿”的有序三元组。"""
    return Fr(falling(n, 3), 27)


def second_moment_exact(n=N):
    """E[(abc)^2] = sum_m C(3, m-3) n^(m) / 3^m，m = 3..6（第 5.3 节）。"""
    return sum(comb(3, m - 3) * Fr(falling(n, m), 3 ** m) for m in range(3, 7))


def conditional_mean(a0, b0, c0, n=N):
    """已经看到 (a0, b0, c0)，还剩 r 次时 E[abc]（第 5.4 节）。"""
    r = n - a0 - b0 - c0
    return (a0 * b0 * c0
            + Fr(r, 3) * (a0 * b0 + b0 * c0 + c0 * a0)
            + Fr(falling(r, 2), 9) * (a0 + b0 + c0)
            + Fr(falling(r, 3), 27))


def conditional_mean_brute(a0, b0, c0, n=N):
    r = n - a0 - b0 - c0
    return sum(pr * (a0 + a) * (b0 + b) * (c0 + c) for (a, b, c), pr in multinomial_pmf(r).items())


def quantile(pmf, q):
    acc = 0
    for v, pr in pmf.items():
        acc += pr
        if acc >= q:
            return v
    return max(pmf)


def lattice_density(n=N):
    """局部极限近似：(a, b) 落在均值格点上的概率 ≈ 1 / (2π sqrt(det Σ))。"""
    var = n * Fr(2, 9)
    cov = -Fr(n, 9)
    det = var * var - cov * cov
    return 1 / (2 * 3.141592653589793 * sqrt(det))


# ---------- 做市：面试官一定成交，挑对他期望更好的一边 ----------

def interviewer_side(centre, half, mu):
    """返回 +1（他在 ask 买）或 -1（他在 bid 卖）；两边一样好时返回 0。"""
    buy = mu - (centre + half)       # 他买的期望
    sell = (centre - half) - mu      # 他卖的期望
    if abs(buy - sell) < 1e-12:
        return 0
    return 1 if buy > sell else -1


def my_edge(centre, half, mu):
    """我这一笔的期望：半宽减去中心的偏差（面试官知道真实均值时）。"""
    return half - abs(centre - mu)


PLANS = {
    "naive": "中心报 7×7×7/10 = 34.3",
    "median": "中心报中位数 31.5",
    "fair_random": "中心报 29.56，方向随他",
    "steer": "中心报 29.56 ± 0.1，引导他买、卖、买、卖",
}


def centres(plan, mu, widths=WIDTHS, delta=0.1):
    if plan == "naive":
        return [34.3] * len(widths)
    if plan == "median":
        return [31.5] * len(widths)
    if plan == "fair_random":
        return [mu] * len(widths)
    if plan == "steer":
        return [mu - delta if i % 2 == 0 else mu + delta for i in range(len(widths))]
    raise KeyError(plan)


def play(plan, x, mu, rng, widths=WIDTHS):
    """四个 market、同一个结果 x：返回我的总盈亏和最后的仓位。"""
    pnl, pos = 0.0, 0
    for c, w in zip(centres(plan, mu, widths), widths):
        h = w / 2
        s = interviewer_side(c, h, mu)
        if s == 0:
            s = rng.choice([1, -1])
        if s == 1:          # 他买，我在 ask 卖出 1 份
            pnl += (c + h) - x
            pos -= 1
        else:               # 他卖，我在 bid 买入 1 份
            pnl += x - (c - h)
            pos += 1
    return pnl, pos


def simulate(plan, reps=200_000, seed=1):
    rng = random.Random(seed)
    pmf = product_pmf()
    vals = [v / SCALE for v in pmf]
    probs = [float(p) for p in pmf.values()]
    mu = float(mean_exact()) / SCALE
    xs = rng.choices(vals, probs, k=reps)
    out = [play(plan, x, mu, rng)[0] for x in xs]
    m = sum(out) / reps
    sd = sqrt(sum((o - m) ** 2 for o in out) / reps)
    return m, sd, out


def summary():
    pmf = product_pmf()
    mu = mean_exact()
    m2 = second_moment_exact()
    sd = sqrt(m2 - mu * mu)
    return dict(mean=float(mu) / SCALE, sd=sd / SCALE, median=quantile(pmf, 0.5) / SCALE,
                mode=max(pmf, key=pmf.get) / SCALE, p_max=float(pmf[343]), p_mode=float(max(pmf.values())),
                p_below20=float(sum(p for v, p in pmf.items() if v < 200)),
                q05=quantile(pmf, 0.05) / SCALE, q95=quantile(pmf, 0.95) / SCALE)


if __name__ == "__main__":
    s = summary()
    print({k: round(v, 4) for k, v in s.items()})
    print("E[abc] =", mean_exact(), "=", float(mean_exact()))
    print("看到 (4,2,1) 后:", float(conditional_mean(4, 2, 1)) / 10, " 看到 (8,4,2) 后:", float(conditional_mean(8, 4, 2)) / 10)
    for plan in PLANS:
        m, sd, _ = simulate(plan, 50_000)
        print(f"{PLANS[plan]:<28} 期望 {m:6.2f}  标准差 {sd:5.2f}")


# ---------- 拓展 ----------

def mean_product_exact(n=N, p=(Fr(1, 3),) * 3):
    """拓展 1：不公平骰子时，枚举所有 (a, b, c) 算 E[abc]（精确分数）。"""
    return sum(pr * a * b * c for (a, b, c), pr in multinomial_pmf(n, p).items())


def mean_product_k_colors(n, k):
    """拓展 2：k 种颜色、公平的 k 面骰子掷 n 次，枚举所有个数组合算 E[各个数的乘积]（精确分数）。"""
    from itertools import combinations_with_replacement
    from collections import Counter
    total = Fr(0)
    def parts(rem, slots):                      # 把 rem 分成 slots 个非负整数（有顺序）
        if slots == 1:
            yield (rem,)
            return
        for first in range(rem + 1):
            for rest in parts(rem - first, slots - 1):
                yield (first,) + rest
    for cnt in parts(n, k):
        coef = factorial(n)
        prod = 1
        for c in cnt:
            coef //= factorial(c)
            prod *= c
        total += Fr(coef * prod, k ** n)
    return total
