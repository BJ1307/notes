"""多人选箱子（第 227 题）。
① 45 人各选 1–5 号之一（每号一个箱子，价值 = 号码），多人选同一号就随机给其中一人。对称混合均衡：每个号码的期望相同，
   k × E[1/(1 + 别人选 k 的人数)] = c。人多时 E[…] ≈ 1/(45 p_k)，所以 p_k ∝ k：约 1/15、2/15、…、5/15，每人期望约 1/3。
② 每号 20 个、多轮：第一轮大家都选 5（选到概率 20/45，没选到的下一轮选 4……），每人 13/3；单独改选 4 只得 4 < 13/3。
③ 每号 9 个（45 个箱子正好 45 人，总价值 135，平均 3）：“大家都选 5”不是均衡（单独选 4 稳拿 4）。
   流体近似：第一轮 21 人选 5、15 人选 4、9 人选 3（概率 7/15、1/3、1/5），没抽中的 18 人下一轮都选 2。
④ 10 人、1–100 号各一个、拿到的人继续：以后各轮对称，每人分到“剩下总价值的 1/10”，所以第一轮选 j 的价值是
   j·E[1/(1 + B_j)] − (j/10)·P(没人和你选一样)。解出期望 c ≈ 67.46，选到的最低号码 75（不考虑以后各轮是 74）。
代码只用来核对。"""
from fractions import Fraction as F
import random
from scipy.optimize import brentq


def share(p, n):
    """E[1/(1 + B)]，B ~ Bin(n − 1, p)：(1 − (1 − p)^n)/(n p)。"""
    return 1.0 if p <= 0 else (1 - (1 - p) ** n) / (n * p)


def part1(n=45, values=(1, 2, 3, 4, 5)):
    def p_of(c, v):
        if v <= c:
            return 0.0
        if v * share(1, n) >= c:
            return 1.0
        return brentq(lambda p: v * share(p, n) - c, 1e-12, 1)
    c = brentq(lambda c: sum(p_of(c, v) for v in values) - 1, 1e-9, max(values))
    return c, [p_of(c, v) for v in values]


def part2_values():
    """每号 20 个、45 人、大家每轮都选剩下最大的号：V3 = 3，V2 = 0.8·4 + 0.2·3，V1 = (20/45)·5 + (25/45)·V2。"""
    V2 = F(20, 25) * 4 + F(5, 25) * 3
    V1 = F(20, 45) * 5 + F(25, 45) * V2
    return V1, V2


def part3_fluid():
    """每号 9 个：第一轮 m5、m4 人选 5、4（超额），9 人选 3。没抽中的人下一轮面对 9 个 2、9 个 1，平均 1.5。
    无差别：(9/m)·v + (1 − 9/m)·1.5 = 3 ⇒ m = 9(v − 1.5)/1.5。"""
    V2 = F(3, 2)
    m5 = 9 * (5 - V2) / (3 - V2)
    m4 = 9 * (4 - V2) / (3 - V2)
    return m5, m4, 45 - m5 - m4


def simulate_part3(my_first, trials=20000, seed=1):
    """其他 44 人第一轮按 (7/15, 1/3, 1/5) 选 5、4、3，之后每轮都选剩下最大的号；你第一轮固定选 my_first，之后也选最大的。
    返回你的平均收益。"""
    rng = random.Random(seed)
    tot = 0.0
    for _ in range(trials):
        boxes = {v: 9 for v in range(1, 6)}
        players = list(range(45))                       # 0 号是你
        got = {}
        first = True
        while players:
            picks = {}
            for p in players:
                if first:
                    if p == 0:
                        v = my_first
                    else:
                        u = rng.random()
                        v = 5 if u < 7 / 15 else (4 if u < 7 / 15 + 1 / 3 else 3)
                else:
                    v = max(k for k in boxes if boxes[k] > 0)
                picks.setdefault(v, []).append(p)
            for v, ps_ in picks.items():
                rng.shuffle(ps_)
                for p in ps_[:boxes[v]]:
                    got[p] = v
                boxes[v] -= min(boxes[v], len(ps_))
            players = [p for p in players if p not in got]
            first = False
        tot += got[0]
    return tot / trials


def part4(n=10, top=100):
    """④：第一轮选 j 的价值 f(j, p) = j·share(p) − (j/n)(1 − p)^(n−1)；等于常数 c。返回 (c, 最低号码, 概率表)。"""
    def f(v, p):
        return v * share(p, n) - (v / n) * (1 - p) ** (n - 1)

    def p_of(c, v):
        if f(v, 0) <= c:
            return 0.0
        if f(v, 1) >= c:
            return 1.0
        return brentq(lambda p: f(v, p) - c, 1e-12, 1)
    c = brentq(lambda c: sum(p_of(c, v) for v in range(1, top + 1)) - 1, 1e-6, top)
    probs = {v: p_of(c, v) for v in range(1, top + 1)}
    return c, min(v for v, p in probs.items() if p > 0), probs


def part4_oneshot(n=10, top=100):
    """只看第一轮（不管以后）：j·share(p) = c。"""
    def p_of(c, v):
        if v <= c:
            return 0.0
        return brentq(lambda p: v * share(p, n) - c, 1e-12, 1) if v * share(1, n) < c else 1.0
    c = brentq(lambda c: sum(p_of(c, v) for v in range(1, top + 1)) - 1, 1e-6, top)
    return c, min(v for v in range(1, top + 1) if p_of(c, v) > 0)


def part4_bounds(n=10, top=100):
    """④ 的纸笔上下界（L = 第一轮会选的最低号码）。
    下界：share(p) ≥ 1 − (n−1)p/2，所以 c = f(j, p_j) ≥ j(0.9 − 4.5 p_j)，而 c ≤ 0.9L，得 p_j ≥ 0.2(1 − L/j)；
          概率加起来不超过 1：0.2 Σ_{j=L}^{100} (1 − L/j) ≤ 1。
    上界：L − 1 没人选，所以 c ≥ 0.9(L − 1)；100 号的概率最大、至少是平均 1/(101 − L)，f 随 p 递减，
          所以 c = f(100, p_100) ≤ f(100, 1/(101 − L))。"""
    def f(v, p):
        return v * share(p, n) - (v / n) * (1 - p) ** (n - 1)
    lower = min(L for L in range(1, top + 1) if 0.2 * sum(1 - L / j for j in range(L, top + 1)) <= 1)
    upper = max(L for L in range(2, top + 1) if 0.9 * (L - 1) <= f(top, 1 / (top + 1 - L)))
    return lower, upper


# ---------- 拓展 ----------

def greedy_values(b, n=45, values=(5, 4, 3, 2, 1)):
    """拓展 2：每号 b 个箱子、n 人、大家每轮都选剩下最大的号（流体：抽签按比例）。
    返回每一轮“还没拿到的人”的期望价值 [V_1, V_2, …] 和每轮选的号。"""
    rounds = []
    left = n
    for v in values:
        if left <= 0:
            break
        rounds.append((v, left, min(b, left)))
        left -= b
    # 倒推：最后一轮所有人都拿到
    V = None
    out = []
    for v, m, got in reversed(rounds):
        V = F(v) if V is None else (F(got, m) * v + F(m - got, m) * V)
        out.append((v, m, V))
    return list(reversed(out))


def greedy_is_equilibrium(b, n=45, values=(5, 4, 3, 2, 1)):
    """每一轮单独改选下一个号（稳拿它）都不更好 ⇔ 每轮的价值不低于下一个号的价值。"""
    vals = greedy_values(b, n, values)
    for (v, m, V) in vals:
        nxt = v - 1
        if nxt >= 1 and V < nxt:
            return False
    return True
