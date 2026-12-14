"""蛇梯棋做市：对“总共掷几次骰子”报价，对手是随机成交的机器人 A 和知道下一次点数的机器人 B。

规则（本页的重构）：
- 格子 1..N，从 1 出发，每次掷一个公平六面骰往前走，走到或越过 N 就结束（不需要正好落在 N）。
- 落在梯子底部就爬到顶上，落在蛇头就滑到蛇尾（jumps = {起点: 终点}）。
- 标的是这局最终一共掷了几次 T，结束时结算。每次掷骰之前，你给两个机器人各报一个 market：
- 机器人 A：给它的 market 固定 1.5 wide；它一半概率买、一半概率卖，各 1 份，不看价格。你也可以这一次不报给它。
- 机器人 B：给它的 market 宽度你定；它知道下一次的点数，所以知道掷完以后的公平价 V'，V' > ask 就买 1 份，
  V' < bid 就卖 1 份。报得很宽它就不成交。
"""
import random
from functools import lru_cache

import numpy as np

BOARDS = {
    "5x5": (25, {}),
    "8x8 蛇 60→21": (64, {60: 21}),
    "8x8 梯 50→62": (64, {50: 62}),
    "10x10": (100, {26: 79, 84: 31}),
}
A_WIDTH = 1.5


def step(N, jumps, s, k):
    """从 s 掷出 k 以后到哪一格；>= N 表示结束。"""
    t = s + k
    if t >= N:
        return N
    return jumps.get(t, t)


def expected_remaining(N, jumps):
    """E[s] = 从格子 s 出发还要掷几次。解一个线性方程组（有蛇时会绕回去，不能简单倒推）。"""
    sq = list(range(1, N))
    idx = {s: i for i, s in enumerate(sq)}
    M = np.eye(len(sq)); b = np.ones(len(sq))
    for s in sq:
        if s in jumps:              # 跳的起点不会停留，随便给一个方程：E[s] = E[终点]
            M[idx[s]] = 0; M[idx[s], idx[s]] = 1; b[idx[s]] = 0
            if jumps[s] < N:
                M[idx[s], idx[jumps[s]]] -= 1
            continue
        for k in range(1, 7):
            t = step(N, jumps, s, k)
            if t < N:
                M[idx[s], idx[t]] -= 1 / 6
    E = np.linalg.solve(M, b)
    out = {s: float(E[idx[s]]) for s in sq}
    out[N] = 0.0
    return out


def renewal(d):
    """没有蛇和梯子、离终点 d 格：(d + 平均越过的格数) / 3.5，平均越过 5/3 格。"""
    return (d + 5 / 3) / 3.5


def jumps_after(N, jumps, s, E):
    """掷完一次以后公平价的变化 V' − V，六种点数各一个。"""
    return [1 + E[step(N, jumps, s, k)] - E[s] for k in range(1, 7)]


def b_profit(changes, bid_off, ask_off):
    """market 是 V + bid_off @ V + ask_off 时，B 一次的期望盈利（也就是你的期望损失）。"""
    return sum(max(c - ask_off, 0) + max(bid_off - c, 0) for c in changes) / 6


def board_table(name):
    N, J = BOARDS[name]
    E = expected_remaining(N, J)
    rows = []
    for s in range(1, N):
        if s in J:
            continue
        ch = jumps_after(N, J, s, E)
        rows.append(dict(s=s, E=E[s], lo=min(ch), hi=max(ch), b_loss=b_profit(ch, -A_WIDTH / 2, A_WIDTH / 2)))
    return E, rows


def visits(N, jumps):
    """一局里平均在每个格子停几次（用来算“危险格平均遇到几次”）。"""
    sq = [s for s in range(1, N) if s not in jumps]
    idx = {s: i for i, s in enumerate(sq)}
    P = np.zeros((len(sq), len(sq)))
    for s in sq:
        for k in range(1, 7):
            t = step(N, jumps, s, k)
            if t < N:
                P[idx[s], idx[t]] += 1 / 6
    start = np.zeros(len(sq)); start[idx[1]] = 1
    v = np.linalg.solve((np.eye(len(sq)) - P).T, start)
    return {s: float(v[idx[s]]) for s in sq}


# ---------------- 模拟一局做市 ----------------

UNLOAD = {1: 0.57, 2: 0.29, 3: 0.0}     # 想让 B 只在“掷出 1 / 掷出 1–2 / 掷出 1–3”时成交：报在两个相邻的 V' − V 中间


def play(name, policy, rng, K=1, fill=1, near=None):
    """policy:
    'A'：每次都给 A 报 1.5 wide，给 B 报得很宽（不成交）；
    'AB'：A 照报；在普通格子（掷一次公平价最多变 ±0.71）上、仓位 |inv| >= K 时，给 B 报一个单边价，
          多头时 ask = V + UNLOAD[fill]，让 B 在掷出小点（游戏变长）时买走 1 份；空头反过来；
    'ABskip'：AB，再加上“下一次可能落到蛇头或梯子底”的格子（往前 1 到 6 格有跳的起点）不给 A 报，免得刚好在跳之前加仓。
    near：离下一个蛇/梯还有几格以内就改用 fill=3（更急着平仓）；None 表示不改。
    返回 (盈亏, 掷了几次, 和 A 成交几次, 和 B 成交几次, 最大 |仓位|)。"""
    N, J = BOARDS[name]
    E, CH, BL = _tables(name)
    starts = sorted(J)
    s, t, cash, inv = 1, 0, 0.0, 0
    na = nb = 0
    maxinv = 0
    while s < N:
        V = t + E[s]
        plain = max(abs(c) for c in CH[s]) <= A_WIDTH / 2 + 1e-12
        k = rng.randint(1, 6)
        Vn = t + 1 + E[step(N, J, s, k)]
        risky = any(1 <= j - s <= 6 for j in starts)          # 下一次可能落到蛇头或梯子底
        if policy != "ABskip" or not risky:                   # 给 A 报价
            if rng.random() < 0.5:
                cash += V + A_WIDTH / 2; inv -= 1             # A 买，我在 ask 卖
            else:
                cash -= V - A_WIDTH / 2; inv += 1             # A 卖，我在 bid 买
            na += 1
        if policy in ("AB", "ABskip") and plain and abs(inv) >= K:
            f = fill
            if near is not None and any(0 < j - s <= near for j in starts):
                f = 3
            off = UNLOAD[f]
            if inv > 0 and Vn > V + off + 1e-12:              # B 买走 1 份
                cash += V + off; inv -= 1; nb += 1
            elif inv < 0 and Vn < V - off - 1e-12:            # B 卖给我 1 份
                cash -= V - off; inv += 1; nb += 1
        maxinv = max(maxinv, abs(inv))
        s = step(N, J, s, k); t += 1
    return cash + inv * t, t, na, nb, maxinv


_TCACHE = {}


def _tables(name):
    if name not in _TCACHE:
        N, J = BOARDS[name]
        E = _E(name)
        CH = {s: jumps_after(N, J, s, E) for s in range(1, N) if s not in J}
        BL = {s: b_profit(c, -A_WIDTH / 2, A_WIDTH / 2) for s, c in CH.items()}
        _TCACHE[name] = (E, CH, BL)
    return _TCACHE[name]


def expected_pnl_A(name):
    """只和 A 做：每一次 +0.75，一局平均掷 E[T] 次（仓位的盈亏期望为 0）。"""
    return A_WIDTH / 2 * _E(name)[1]


_ECACHE = {}


def _E(name):
    if name not in _ECACHE:
        _ECACHE[name] = expected_remaining(*BOARDS[name])
    return _ECACHE[name]


def simulate(name, policy, games=20_000, seed=1, **kw):
    rng = random.Random(seed)
    out = np.array([play(name, policy, rng, **kw) for _ in range(games)])
    return dict(mean=out[:, 0].mean(), sd=out[:, 0].std(), T=out[:, 1].mean(), na=out[:, 2].mean(),
                nb=out[:, 3].mean(), maxinv=out[:, 4].mean(), pnl=out[:, 0])


if __name__ == "__main__":
    for name, (N, J) in BOARDS.items():
        E = _E(name)
        print(f"{name:<14} E[T] = {E[1]:.3f}   无蛇无梯的公式 {renewal(N - 1):.3f}   只和 A 做的期望 {expected_pnl_A(name):.2f}")
    print()
    for name in BOARDS:
        for pol, kw in (("A", {}), ("AB", {}), ("ABskip", {}), ("ABskip", dict(near=18))):
            r = simulate(name, pol, 4000, **kw)
            print(f"{name:<14} {pol:<7}{str(kw):<12} 期望 {r['mean']:6.2f}  标准差 {r['sd']:6.2f}  A {r['na']:5.1f} 次  B {r['nb']:4.2f} 次  最大仓位 {r['maxinv']:.1f}")


# ---------- 拓展 ----------

def rolls_variant(N, dice=1, exact=False):
    """拓展：没有蛇和梯子、从第 1 格走到第 N 格的期望投掷次数。
    dice：一次掷几个六面骰（点数相加）；exact=True：必须正好落在终点，多出来就原地不动。"""
    from itertools import product
    pmf = {}
    for r in product(range(1, 7), repeat=dice):
        pmf[sum(r)] = pmf.get(sum(r), 0) + 1 / 6 ** dice
    E = {N: 0.0}
    for s in range(N - 1, 0, -1):                       # 只往前走，可以从终点往回倒推
        stay = sum(p for k, p in pmf.items() if exact and s + k > N)
        move = sum(p * E[min(s + k, N)] for k, p in pmf.items() if not (exact and s + k > N))
        E[s] = (1 + move) / (1 - stay)
    return E
