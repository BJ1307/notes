"""抽奖游戏：10 个奖品，每个单独抽，中奖概率 = 你的票数 ÷ 总票数，票 1 块一张。

你前 5 轮只看，第 6–10 轮参加。另外 4 个玩家：
  A：买 25 − 你上一轮的票数（你没参加时就是 25）
  B：每轮 0 到 20 张，均匀随机
  C：按奖品类型，买价值的固定比例
  D：只在某一种类型上买 20 张，其他类型 0 张
奖品表是假设的（面经没有给具体数字），见 PRIZES。
"""
import numpy as np

TYPES = ["现金券", "电子产品", "美食", "旅行"]
C_RATE = {"现金券": 0.10, "电子产品": 0.20, "美食": 0.05, "旅行": 0.15}   # C 买价值的多少比例
D_TYPE = "电子产品"                                                       # D 只在这一类上买 20 张
A_BASE = 25
B_MAX = 20
B_VALUES = np.arange(B_MAX + 1)                                           # B 的 21 种取值，各 1/21

# 假设的奖品表：(类型, 价值)
PRIZES = [("美食", 40), ("现金券", 100), ("电子产品", 150), ("旅行", 200), ("美食", 60),
          ("现金券", 80), ("旅行", 300), ("电子产品", 250), ("美食", 50), ("现金券", 30)]
FIRST = 5                                                                  # 第 6 轮（下标 5）开始参加
NMAX = 400                                                                 # 一轮最多考虑买多少张


def c_tickets(kind, value):
    """C 的票数：价值乘比例，四舍五入（0.5 进位）。"""
    return int(C_RATE[kind] * value + 0.5)


def d_tickets(kind):
    """D 的票数：只在一种类型上买 20。"""
    return 20 if kind == D_TYPE else 0


def a_tickets(prev_mine):
    """A 的票数：25 减去你上一轮买的，最少 0。"""
    return max(0, A_BASE - prev_mine)


def fixed_others(t, prev_mine):
    """第 t 轮除 B 以外的人一共买多少（B 是随机的，单独算）。"""
    kind, value = PRIZES[t]
    return a_tickets(prev_mine) + c_tickets(kind, value) + d_tickets(kind)


def ev_curve(value, fixed, nmax=NMAX):
    """买 n = 0..nmax 张时，这一轮的期望利润 E[n V / (n + fixed + B)] − n，对 B 的 21 种取值平均。"""
    n = np.arange(nmax + 1)[:, None].astype(float)
    tot = n + fixed + B_VALUES[None, :]
    p = np.divide(n, tot, out=np.zeros_like(tot), where=tot > 0)
    return value * p.mean(axis=1) - n[:, 0]


def closed_form(value, others):
    """其他人一共 O 张（确定）时的最优票数 √(VO) − O 和最大利润 (√V − √O)²。"""
    if value <= others:
        return 0.0, 0.0
    return np.sqrt(value * others) - others, (np.sqrt(value) - np.sqrt(others)) ** 2


def solve(first=FIRST, prizes=None):
    """从最后一轮往前倒推。状态是你上一轮买了几张（超过 25 和 25 一样，A 都是 0）。
    返回 V[t][s]（从第 t 轮开始、上一轮买了 s 张时的最大期望利润）和最优票数 N[t][s]。"""
    prizes = prizes or PRIZES
    T = len(prizes)
    V = np.zeros((T + 1, A_BASE + 1))
    N = np.zeros((T, A_BASE + 1), int)
    for t in range(T - 1, first - 1, -1):
        kind, value = prizes[t]
        for s in range(A_BASE + 1):
            fixed = max(0, A_BASE - s) + c_tickets(kind, value) + d_tickets(kind)
            tot = ev_curve(value, fixed) + V[t + 1][np.minimum(np.arange(NMAX + 1), A_BASE)]
            N[t, s] = int(np.argmax(tot))
            V[t, s] = tot[N[t, s]]
    return V, N


def myopic_choice(t, assumed_fixed):
    """只看这一轮：按你以为的其他人票数，取这一轮期望利润最大的票数。"""
    return int(np.argmax(ev_curve(PRIZES[t][1], assumed_fixed)))


def play(policy, first=FIRST):
    """按策略玩第 first..9 轮，返回每轮的票数、A 的票数、其他人（不含 B）的票数和期望利润。
    policy:
      "dp"      一开始就知道 A 的规律，按倒推的最优
      "myopic"  知道 A 的规律，但每轮只看这一轮
      "naive"   一直以为 A 永远买 25，每轮只看这一轮
      "learn"   一开始以为 A 永远买 25；看到第 7 轮 A 的票数后发现规律，从第 8 轮起按倒推的最优
    """
    V, N = solve(first)
    prev, rows = 0, []
    for t in range(first, len(PRIZES)):
        kind, value = PRIZES[t]
        true_fixed = fixed_others(t, prev)
        knows = policy in ("dp", "myopic") or (policy == "learn" and t >= first + 2)
        if policy == "dp" or (policy == "learn" and knows):
            n = int(N[t, min(prev, A_BASE)])
        elif policy == "myopic":
            n = myopic_choice(t, true_fixed)
        else:                                                   # 以为 A 永远是 25
            n = myopic_choice(t, A_BASE + c_tickets(kind, value) + d_tickets(kind))
        ev = ev_curve(value, true_fixed)[n]
        rows.append(dict(t=t + 1, kind=kind, value=value, n=n, A=a_tickets(prev), fixed=true_fixed, ev=ev))
        prev = n
    return rows


def observe(seed=0, first=FIRST):
    """前 5 轮观察到的各玩家票数（B 是随机的，这是一次模拟）。"""
    rng = np.random.default_rng(seed)
    out = []
    for t in range(first):
        kind, value = PRIZES[t]
        out.append(dict(t=t + 1, kind=kind, value=value, A=A_BASE, B=int(rng.integers(0, B_MAX + 1)),
                        C=c_tickets(kind, value), D=d_tickets(kind)))
    return out


def simulate(policy, games=20000, seed=1):
    """按策略玩很多次（B 真的随机抽），返回每局的实际利润（中奖拿价值，减去票钱）。"""
    rows = play(policy)
    rng = np.random.default_rng(seed)
    total = np.zeros(games)
    for r in rows:
        b = rng.integers(0, B_MAX + 1, games)
        win = rng.random(games) < r["n"] / np.maximum(r["n"] + r["fixed"] + b, 1)
        total += np.where(win, r["value"], 0) - r["n"]
    return total


def const_value(t0, first_prev=None):
    """假如 A 永远买 25（不看你）：从第 t0 轮起每轮只看这一轮就是最优，返回这些轮的期望利润之和。"""
    tot = 0.0
    for t in range(t0, len(PRIZES)):
        kind, value = PRIZES[t]
        tot += ev_curve(value, A_BASE + c_tickets(kind, value) + d_tickets(kind)).max()
    return tot


def bayes(q, first=FIRST):
    """你认为 A 有 q 的概率是“25 减你上一轮”、1 − q 的概率永远买 25。
    第 6、7 轮要在不知道的情况下决定（第 7 轮 A 买多少要等这一轮结束才看到），第 8 轮起已经知道。
    返回 (最优的第 6 轮票数, 第 7 轮票数, 期望利润)。"""
    V, _ = solve(first)
    t6, t7 = first, first + 1
    (k6, v6), (k7, v7) = PRIZES[t6], PRIZES[t7]
    c6 = c_tickets(k6, v6) + d_tickets(k6)
    c7 = c_tickets(k7, v7) + d_tickets(k7)
    r6 = ev_curve(v6, A_BASE + c6)                                        # 第 6 轮：A 一定是 25
    rest_const = const_value(t7 + 1)
    best = (-1e9, 0, 0)
    n7s = np.minimum(np.arange(NMAX + 1), A_BASE)
    curve7_const = ev_curve(v7, A_BASE + c7)
    for n6 in range(0, 101):
        react = ev_curve(v7, max(0, A_BASE - n6) + c7) + V[t7 + 1][n7s]  # A 会反应：第 7 轮 A = 25 − n6
        tot7 = q * react + (1 - q) * (curve7_const + rest_const)
        n7 = int(np.argmax(tot7))
        val = r6[n6] + tot7[n7]
        if val > best[0]:
            best = (val, n6, n7)
    return best[1], best[2], best[0]


def next_prize_gain(value_now, kind_now, values_next, kind_next="旅行", prev=0):
    """只有两轮（这一轮和下一轮）时：知道 A 会反应、并且利用它，比每轮只看这一轮多赚多少。
    返回 (最优的这一轮票数, 只看这一轮的票数, 多赚的期望利润) 三个数组。"""
    out = []
    for vn in values_next:
        prizes = [(kind_now, value_now), (kind_next, vn)]
        V, N = solve(0, prizes)
        fixed0 = max(0, A_BASE - prev) + c_tickets(kind_now, value_now) + d_tickets(kind_now)
        n_my = int(np.argmax(ev_curve(value_now, fixed0)))
        fixed1 = max(0, A_BASE - n_my) + c_tickets(kind_next, vn) + d_tickets(kind_next)
        my_val = ev_curve(value_now, fixed0)[n_my] + ev_curve(vn, fixed1).max()
        out.append((N[0, min(prev, A_BASE)], n_my, V[0, min(prev, A_BASE)] - my_val))
    return np.array(out).T
