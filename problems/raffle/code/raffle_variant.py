"""另一份面经的版本：P1 = 25 − 你上一轮的票数，P2 永远 30，P3 = 价值 ÷ 类型常数，P4 随机、平均 10。
和第一页的唯一区别是 D（只买电子产品 20 张）换成了“每轮都买 30 张”的 P2。其余沿用 raffle.py。"""
import numpy as np

import raffle as R

P2 = 30


def fixed_others(t, prev_mine, p2=P2):
    kind, value = R.PRIZES[t]
    return R.a_tickets(prev_mine) + R.c_tickets(kind, value) + p2


def solve(p2=P2, first=R.FIRST):
    """倒推：状态是你上一轮的票数（超过 25 按 25）。返回 V、N（同 raffle.solve）。"""
    T = len(R.PRIZES)
    V = np.zeros((T + 1, R.A_BASE + 1))
    N = np.zeros((T, R.A_BASE + 1), int)
    for t in range(T - 1, first - 1, -1):
        kind, value = R.PRIZES[t]
        for s in range(R.A_BASE + 1):
            fixed = R.a_tickets(s) + R.c_tickets(kind, value) + p2
            tot = R.ev_curve(value, fixed) + V[t + 1][np.minimum(np.arange(R.NMAX + 1), R.A_BASE)]
            N[t, s] = int(np.argmax(tot))
            V[t, s] = tot[N[t, s]]
    return V, N


def myopic(p2=P2, first=R.FIRST):
    """知道规则但只看这一轮：每轮取这一轮最优，A 会照着你的票数反应。返回每轮 (票数, 这一轮的期望利润) 和合计。"""
    prev, rows = 0, []
    for t in range(first, len(R.PRIZES)):
        kind, value = R.PRIZES[t]
        ev = R.ev_curve(value, fixed_others(t, prev, p2))
        n = int(np.argmax(ev))
        rows.append((n, float(ev[n])))
        prev = n
    return rows, sum(e for _, e in rows)


def path(p2=P2, first=R.FIRST):
    """按倒推的最优策略走一遍：每轮的 (奖品, O 的确定部分, 票数, 这一轮的期望利润)。"""
    V, N = solve(p2, first)
    prev, rows = 0, []
    for t in range(first, len(R.PRIZES)):
        kind, value = R.PRIZES[t]
        fixed = fixed_others(t, prev, p2)
        n = N[t, min(prev, R.A_BASE)]
        rows.append((f"{kind} {value}", fixed, int(n), float(R.ev_curve(value, fixed)[n])))
        prev = n
    return rows, float(V[first, 0])
