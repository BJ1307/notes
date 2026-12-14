"""[0, 1] 均匀手牌的下注—弃牌扑克：底池 200，A 可以过牌或下注 100。只用来核对页面里的手算。

记账：A 的收益 = 最后拿到的底池 − 自己后来投入的钱。A 和 B 的收益加起来恒等于 200。
"""
from fractions import Fraction as F


def a_ev(bet_region, call_threshold, grid=4000):
    """A 在 bet_region(x) 为真时下注；B 在 y > c 时跟注。数值积分 A 的期望收益。"""
    c = call_threshold
    tot = 0.0
    for i in range(grid):
        x = (i + 0.5) / grid
        if bet_region(x):
            # B 弃牌（y ≤ c）：A 拿 200；B 跟注：A 赢 300 或输 100
            if x <= c:
                ev = 200 * c - 100 * (1 - c)
            else:
                ev = 200 * c + 300 * (x - c) - 100 * (1 - x)
        else:
            ev = 200 * x
        tot += ev
    return tot / grid


def a_ev_exact_equilibrium():
    """均衡：x < 1/10 诈唬、x > 7/10 价值下注，B 在 y > 2/5 时跟注。精确值。"""
    b, a, c = F(1, 10), F(7, 10), F(2, 5)
    check = 100 * (a * a - b * b)                     # ∫_b^a 200x dx
    bluff = b * (200 * c - 100 * (1 - c))
    value = (200 * (1 - a * a) - 140 * (1 - a))       # ∫_a^1 (400x − 140) dx，140 = 100 + 100c
    return check + bluff + value


def solve_equilibrium():
    """三条无差异方程：3b = 1 − a；300c − 100 = 200b；a = (1 + c)/2。"""
    c = F(2, 5)
    return (3 * c - 1) / 2, (1 + c) / 2, c


def b_call_ev(y, bluff_hi, value_lo):
    """A 的下注范围 [0, b] ∪ [a, 1]，B 手牌 y 跟注的期望（相对弃牌）。"""
    lo = min(y, bluff_hi)                            # 打得过的诈唬
    win = lo + max(0.0, y - value_lo)                # 打得过的价值下注
    tot = bluff_hi + (1 - value_lo)
    return (300 * win - 100 * (tot - win)) / tot


def best_b_threshold_vs_half():
    """A 在 x > 1/2 时下注：B 跟注当且仅当 800y − 500 > 0，即 y > 5/8。"""
    return F(5, 8)


def general_equilibrium(r):
    """底池 P、下注 s，r = s/P。三条无差异：B 在 c：(1 + r) b = r (1 − a)；A 在 b：c − r(1 − c) = b；A 在 a：a = (1 + c)/2。
    返回 (b, a, c)（精确分数）。"""
    r = F(r)
    c = r * (3 + 2 * r) / (2 * (1 + r) ** 2 + r)
    a = (1 + c) / 2
    b = (1 + r) * c - r
    return b, a, c


def general_a_ev(r, P=1):
    """均衡下 A 的期望（以底池 P 为单位），以及对每个门槛的最优反应核对。"""
    r = F(r)
    s = r * P
    b, a, c = general_equilibrium(r)
    check = P * (a * a - b * b) / 2                                   # ∫_b^a P x dx
    bluff = b * (P * c - s * (1 - c))
    # x > a：P c + (P + s)(x − c) − s(1 − x)，对 x 从 a 到 1 积分
    value = (P * c - (P + s) * c - s) * (1 - a) + (P + 2 * s) * (1 - a * a) / 2
    return check + bluff + value


def best_response_gaps(r, grid=2001):
    """给定均衡门槛，数值检查：A 在 [0,1] 上“下注 − 过牌”的符号是否和 (x < b 或 x > a) 一致；B 跟注期望的符号是否和 y > c 一致（无差异区间除外）。"""
    b, a, c = (float(v) for v in general_equilibrium(r))
    r = float(r)
    okA = okB = True
    for i in range(grid):
        x = i / (grid - 1)
        bet = c - r * (1 - c) if x <= c else c + (1 + r) * (x - c) - r * (1 - x)
        diff = bet - x
        if (x < b - 1e-9 or x > a + 1e-9) and diff < -1e-9:
            okA = False
        if b + 1e-9 < x < a - 1e-9 and diff > 1e-9:
            okA = False
        y = x
        win = min(y, b) + max(0.0, y - a)
        tot = b + 1 - a
        callev = ((1 + r) * win - r * (tot - win)) / tot
        if y < b - 1e-9 and callev > 1e-9:
            okB = False
        if y > a + 1e-9 and callev < -1e-9:
            okB = False
    return okA, okB
