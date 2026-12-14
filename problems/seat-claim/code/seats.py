"""五人轮流领钱、抢下一轮 1 号位（第 143 题）。
5 个人按顺时针坐（玩家 0 到 4）。每轮 1 到 5 号位依次行动，原本分别拿 10、9、8、7、6。
轮到时可以拿钱，或者放弃这轮的钱、claim 下一轮的 1 号位；每轮最多一人 claim（先轮到的人先 claim）。
有人 claim，下一轮从 claim 者开始按顺时针重新编号；没人 claim，座位不变。
策略：玩家在哪些号位会 claim（只看号位、且这轮还没人 claim）。整局的状态就是“谁坐 1 号位”。"""
from fractions import Fraction as F
from itertools import product

PAY = {1: 10, 2: 9, 3: 8, 4: 7, 5: 6}
N = 5


def seat_of(player, first):
    """first 号玩家坐 1 号位时，player 坐几号位。"""
    return (player - first) % N + 1


def play_round(first, strategies):
    """一轮：返回 (每人这轮拿到的钱, 下一轮坐 1 号位的人)。strategies[p] 是玩家 p 会 claim 的号位集合。"""
    got = [0] * N
    claimant = None
    for seat in range(1, N + 1):
        p = (first + seat - 1) % N
        if claimant is None and seat in strategies[p]:
            claimant = p                                   # 放弃这轮的钱
        else:
            got[p] = PAY[seat]
    return got, (claimant if claimant is not None else first)


def long_run(strategies, first=0):
    """从 first 坐 1 号位开始一直玩，状态会进入循环；返回 (每人在循环里的每轮平均, 循环里的轮次记录)。"""
    seen, hist = {}, []
    s = first
    while s not in seen:
        seen[s] = len(hist)
        got, nxt = play_round(s, strategies)
        hist.append((s, got))
        s = nxt
    cyc = hist[seen[s]:]
    avg = [F(sum(g[p] for _, g in cyc), len(cyc)) for p in range(N)]
    return avg, cyc


def everyone(seat_set):
    return [set(seat_set)] * N


def best_response(others, me=0):
    """其他人用策略 others（号位集合），我在 32 种“在哪些号位 claim”里挑长期平均最高的（对每个起点都算，取最差的起点）。"""
    best = None
    for bits in product([0, 1], repeat=N):
        mine = {k + 1 for k in range(N) if bits[k]}
        strat = [set(others)] * N
        strat[me] = mine
        vals = [long_run(strat, first)[0][me] for first in range(N)]
        score = min(vals)
        if best is None or score > best[0]:
            best = (score, mine, vals)
    return best


def is_stable(seat_set):
    """“所有人都在这些号位 claim”是不是稳定：任何一个人单独换成 32 种策略里的任何一种，
    从任何起点出发的长期平均都不会更高。返回 (是否稳定, 大家的长期平均, 最好的偏离能拿到的)。"""
    base = [long_run(everyone(seat_set), first)[0][0] for first in range(N)]
    best_dev = None
    for bits in product([0, 1], repeat=N):
        strat = everyone(seat_set)
        strat[0] = {k + 1 for k in range(N) if bits[k]}
        vals = [long_run(strat, first)[0][0] for first in range(N)]
        gain = max(v - b for v, b in zip(vals, base))
        if best_dev is None or gain > best_dev[0]:
            best_dev = (gain, strat[0], vals)
    return best_dev[0] <= 0, base, best_dev


def deviation_average(k):
    """其他人都在 5 号位 claim、你每次在 k 号位 claim：你的循环是 1 到 k − 1 号位拿钱、k 号位拿 0，平均 Σ(11 − j)/k。"""
    return F(sum(PAY[j] for j in range(1, k)), k)


# ---------- 拓展：一般的奖金和人数 ----------

def long_run_general(pay, strategies, first=0):
    """n = len(pay) 个人，号位 j（从 1 数）拿 pay[j − 1]。规则同上。返回每人在循环里的每轮平均。"""
    n = len(pay)
    seen, hist, s = {}, [], first
    while s not in seen:
        seen[s] = len(hist)
        got, claimant = [0] * n, None
        for seat in range(1, n + 1):
            p = (s + seat - 1) % n
            if claimant is None and seat in strategies[p]:
                claimant = p
            else:
                got[p] = pay[seat - 1]
        hist.append(got)
        s = claimant if claimant is not None else s
    cyc = hist[seen[s]:]
    return [F(sum(g[p] for g in cyc), len(cyc)) for p in range(n)]


def stable_last_seat(pay):
    """“大家都在最后一个号位 claim”稳不稳定：玩家 0 单独换成 2^n 种做法里的任何一种，从任何起点出发都不更好。"""
    n = len(pay)
    base = [long_run_general(pay, [{n}] * n, first)[0] for first in range(n)]
    for bits in product([0, 1], repeat=n):
        strat = [{n}] * n
        strat[0] = {k + 1 for k in range(n) if bits[k]}
        for first in range(n):
            if long_run_general(pay, strat, first)[0] > base[first]:
                return False
    return True


def cycle_average(pay, k):
    """别人都在最后一个号位 claim、你在 k 号位 claim 时你的循环平均：(pay_1 + … + pay_{k−1})/k。"""
    return F(sum(pay[:k - 1]), k)
