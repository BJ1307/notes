"""99 个绿球、1 个红球（第 152 题）：一个个不放回地摸，随时可以停。
绿球 +1 美元，摸到红球游戏结束、钱全没。追问：再加一个蓝球。
蓝球有两种读法：mode="final" 让最后的奖金翻倍（之后每个绿球值 2）；mode="now" 只把当前的钱翻倍（之后绿球仍值 1）。"""
from fractions import Fraction as F
from functools import lru_cache


def solve(greens=99, blue=False, mode="final"):
    """返回 (期望, 决策函数)。状态：剩余绿球 G、蓝球是否还在 b、当前的钱 k、每个绿球的价值 m。"""

    @lru_cache(maxsize=None)
    def V(G, b, k, m):
        n = G + 1 + b                                   # 剩余球数（红球还在）
        draw = F(0)
        if G:
            draw += F(G, n) * V(G - 1, b, k + m, m)     # 摸到绿球
        if b:
            m2 = 2 * m if mode == "final" else m
            draw += F(1, n) * V(G, 0, 2 * k, m2)        # 摸到蓝球
        # 摸到红球：得 0，不用加
        return max(F(k), draw)

    def go(G, b, k, m):                                # True 表示该继续摸
        return V(G, b, k, m) > k

    return V(greens, int(blue), 0, 1), go, V


def stop_threshold(greens=99):
    """没有蓝球时：手里 k 元、还剩 G 个绿球，继续当且仅当 G > k；从头开始就是摸到 ⌈greens/2⌉ 个绿球停。"""
    return (greens + 1) // 2


def ev_threshold(t, greens=99):
    """没有蓝球、摸到 t 个绿球就停的期望：t × P(红球在前 t 个绿球之后) = t (greens + 1 − t)/(greens + 1)。"""
    return F(t * (greens + 1 - t), greens + 1)


def ev_blue_final(greens=99):
    """蓝球让奖金翻倍时的闭式：蓝球前面的绿球数 g_B 在 0..greens 上均匀。
    g_B < 50：摸到 50 个绿球停，拿 100，红球要排在这 51 个球之后；g_B ≥ 50：摸到蓝球立刻停，拿 2 g_B。"""
    n = greens + 2                                      # 绿 + 红 + 蓝
    t = (greens + 1) // 2
    tot = F(0)
    for gB in range(greens + 1):
        if gB < t:
            tot += F(2 * t * (n - 1 - t), n)            # 红球在前 t+1 个非红球之后
        else:
            tot += F(2 * gB * (n - 1 - gB), n)          # 红球在蓝球之后
    return tot / (greens + 1)


def ev_blue_now(greens=99):
    """蓝球只把当前的钱翻倍时的闭式。蓝球前有 g_B 个绿球（0..greens 均匀），翻倍后手里 2 g_B。
    之后再摸 a 个绿球，手里 2 g_B + a，还剩 greens − g_B − a 个绿球；一步法：手里的钱 ≥ 剩余绿球数就停，
    即 a* = max(0, ⌈(greens − 3 g_B)/2⌉)。拿到 2 g_B + a* 的前提是红球排在前 g_B + 1 + a* 个非红球之后。"""
    n = greens + 2
    tot = F(0)
    for gB in range(greens + 1):
        a = max(0, -(-(greens - 3 * gB) // 2))
        tot += F((2 * gB + a) * (n - 1 - gB - a), n)
    return tot / (greens + 1)


def simulate(trials=200_000, mode="final", seed=1):
    """按 solve 给出的最优策略模拟。"""
    import random
    rng = random.Random(seed)
    _, go, _ = solve(99, True, mode)
    total = 0
    for _ in range(trials):
        bag = ["G"] * 99 + ["R", "B"]
        rng.shuffle(bag)
        G, b, k, m = 99, 1, 0, 1
        for x in bag:
            if not go(G, b, k, m):
                break
            if x == "R":
                k = 0
                break
            if x == "G":
                G -= 1; k += m
            else:
                b = 0; k *= 2
                if mode == "final":
                    m *= 2
        total += k
    return total / trials


# ---------- 拓展 ----------

def solve_reds(greens=99, reds=1):
    """拓展 1：r 个红球（摸到任何一个都清零结束），没有蓝球。返回 (期望, 停的绿球数)。"""
    @lru_cache(maxsize=None)
    def V(G, k):
        draw = F(G, G + reds) * V(G - 1, k + 1) if G else F(0)
        return max(F(k), draw)
    stop = next(g for g in range(greens + 1) if V(greens - g, g) == g)
    return V(greens, 0), stop


def ev_reds_formula(greens=99, reds=1):
    """手算：停在 g* = ⌈greens/(reds + 1)⌉ 个绿球；成功当且仅当前 g* 次摸的都是绿球。"""
    g = -(-greens // (reds + 1))
    p = F(1)
    for i in range(g):
        p *= F(greens - i, greens + reds - i)
    return g * p, g


def solve_mult(greens=99, c=F(2)):
    """拓展 2：蓝球把当前的钱乘 c（之后绿球仍值 1）。返回 (期望, 蓝球出现前第一次停的绿球数，None 表示不停)。"""
    c = F(c)

    @lru_cache(maxsize=None)
    def V(G, b, k):
        n = G + 1 + b
        draw = F(0)
        if G:
            draw += F(G, n) * V(G - 1, b, k + 1)
        if b:
            draw += F(1, n) * V(G, 0, c * k)
        return max(k, draw)
    stop = next((g for g in range(greens + 1) if V(greens - g, 1, F(g)) == g), None)
    return V(greens, 1, F(0)), stop
