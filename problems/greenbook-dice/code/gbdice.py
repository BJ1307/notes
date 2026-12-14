"""绿皮书的两道掷骰子题（第 180 题）。
版本一（继续条件）：每次掷都拿点数那么多钱；掷出 4、5、6 可以再掷，掷出 1、2、3 游戏结束。期望 E = 3.5 + ½E = 7。
版本二（倒推的停止问题）：最多掷 n 次，可以随时停，拿最后一次的点数。E₁ = 3.5，E₂ = 4.25，E₃ = 14/3。
纸笔是主线，代码只用来核对。"""
from fractions import Fraction as F
import random

FACES = range(1, 7)


def continue_game(cont=(4, 5, 6)):
    """每次拿点数；点数在 cont 里就再掷。E = (平均点数) + P(继续)·E → E = 3.5/(1 − P(继续))。"""
    mean = F(sum(FACES), 6)
    pc = F(len(cont), 6)
    return mean / (1 - pc)


def continue_game_by_steps(cont=(4, 5, 6), steps=200):
    """另一种写法：第 j 次掷发生的概率是 P(继续)^{j−1}，每次平均 3.5，加起来。"""
    pc = F(len(cont), 6)
    return sum(F(7, 2) * pc ** j for j in range(steps))


def up_to(n):
    """最多掷 n 次、拿最后一次：E_{k+1} = 平均 max(点数, E_k)。返回 [E_1, ..., E_n] 和每一步“留下”的最小点数。"""
    E = [F(7, 2)]
    keep = [1]
    for _ in range(n - 1):
        prev = E[-1]
        E.append(sum(max(F(v), prev) for v in FACES) / 6)
        keep.append(min(v for v in FACES if v > prev))
    return E, keep


def continuous(n, exact=True):
    """U[0,1] 版本：a_1 = 1/2，a_{k+1} = (1 + a_k²)/2。分数的位数每步翻倍，n 大时用 exact=False。"""
    a = [F(1, 2) if exact else 0.5]
    for _ in range(n - 1):
        a.append((1 + a[-1] ** 2) / 2)
    return a


def simulate_continue(trials=200_000, seed=1):
    rng = random.Random(seed)
    tot = 0
    for _ in range(trials):
        while True:
            x = rng.randint(1, 6)
            tot += x
            if x <= 3:
                break
    return tot / trials


# ---------- 第 3 问：门槛变成 6 以后 ----------

def gap_to_six(n):
    """6 − E_n；E_k 超过 5 以后门槛是 6，6 − E_{k+1} = (5/6)(6 − E_k)。"""
    E, _ = up_to(n)
    return [6 - e for e in E]


# ---------- 拓展 ----------

def pig(cap=200):
    """拓展 1：每次把点数加到总数上；掷出 1 总数清零并结束；可以随时停下拿走总数。
    V(S) = max(S, (1/6)·0 + (1/6)·Σ_{v=2..6} V(S + v))，S 很大时一定停。返回 V(0) 和停下的门槛。"""
    V = {}
    for S in range(cap + 6, -1, -1):
        if S > cap:
            V[S] = F(S)
            continue
        roll = sum(V[S + v] for v in range(2, 7)) / 6
        V[S] = max(F(S), roll)
    stop = min(S for S in range(1, cap) if V[S] == S and all(V[t] == t for t in range(S, cap)))
    return V[0], stop


def pig_threshold_value(T=20, cap=400):
    """固定策略“总数不少于 T 就停”的期望（核对用）。"""
    W = {}
    for S in range(cap + 6, -1, -1):
        if S >= T:
            W[S] = F(S)
        else:
            W[S] = sum(W[S + v] for v in range(2, 7)) / 6
    return W[0]
