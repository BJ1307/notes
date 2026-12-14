"""奖品 H ~ Bin(200, 1/2) 的密封报价。风险中性只看期望：E[H] = 100。
你报 b、对手报 c（非负整数）。b ≥ c 你赢，得 100 − b；c > b 对手赢，得 100 − c。
承诺问题里你公布报价分布（字典：报价 → 概率），对手看到分布后选一个报价。所有概率用分数精确算。"""
from fractions import Fraction as F
from math import comb

V = 100
BIDS = range(0, V + 2)                       # 0 到 101；报 101 以上对任何人都只亏


def you(b, c, tie="you"):
    """你的收益。tie = "you"：同价你赢（原题）；tie = "opp"：同价对手赢（拓展 2）。"""
    return V - b if (b >= c if tie == "you" else b > c) else 0


def opp(b, c, tie="you"):
    return V - c if (c > b if tie == "you" else c >= b) else 0


def pure_ne(tie="you"):
    """同时报价的纯策略纳什均衡：谁也不能单独改报价变得更好。"""
    return [(b, c) for b in BIDS for c in BIDS
            if all(you(b, c, tie) >= you(x, c, tie) for x in BIDS) and all(opp(b, c, tie) >= opp(b, y, tie) for y in BIDS)]


def rationalizable():
    """反复删掉“对任何（还没删的）对手报价都不是最优反应”的报价，剩下的就是只靠“理性 + 知道规则”推不掉的。"""
    A, Bset = set(BIDS), set(BIDS)
    while True:
        A2 = {b for b in A if any(you(b, c) == max(you(x, c) for x in A) for c in Bset)}
        B2 = {c for c in Bset if any(opp(b, c) == max(opp(b, y) for y in Bset) for b in A)}
        if A2 == A and B2 == Bset:
            return sorted(A), sorted(Bset)
        A, Bset = A2, B2


def against(dist_opp):
    """第 2 问：对手按分布报价，你每个报价的期望收益。"""
    return {b: sum(p * you(b, c) for c, p in dist_opp.items()) for b in BIDS}


def opp_payoff(b, dist_opp):
    """你报 b、对手按分布报价时，对手的期望收益。"""
    return sum(p * opp(b, c) for c, p in dist_opp.items())


def uniform(a, b):
    return {x: F(1, b - a + 1) for x in range(a, b + 1)}


def respond(dist, tie="you"):
    """承诺：对手看到你的分布，挑期望收益最大的报价。返回 (对手的最大收益, 所有最优报价,
    对手挑对你最好的那个时你的收益, 挑对你最差的那个时你的收益)。"""
    val = {c: sum(p * opp(x, c, tie) for x, p in dist.items()) for c in BIDS}
    best = max(val.values())
    brs = [c for c in BIDS if val[c] == best]
    mine = [sum(p * you(x, c, tie) for x, p in dist.items()) for c in brs]
    return best, brs, max(mine), min(mine)


def best_uniform():
    """第 3 问：在所有 U(a, b) 里找最好的。返回 (乐观最优, 稳健最优)，每个是 (你的收益, a, b, 对手最优报价)。
    乐观：对手在一样好的报价里挑对你好的；稳健：挑对你差的（等价于要求最优报价唯一时不吃亏）。"""
    opt = rob = None
    for a in range(0, V + 1):
        for b in range(a, V + 1):
            _, brs, hi, lo = respond(uniform(a, b))
            if opt is None or hi > opt[0]:
                opt = (hi, a, b, brs)
            if rob is None or lo > rob[0]:
                rob = (lo, a, b, brs)
    return opt, rob


def best_two_point(tie="you"):
    """第 4 问：两个不同报价 x < y 各 1/2。"""
    opt = rob = None
    for x in range(0, V + 1):
        for y in range(x + 1, V + 1):
            _, brs, hi, lo = respond({x: F(1, 2), y: F(1, 2)}, tie)
            if opt is None or hi > opt[0]:
                opt = (hi, x, y, brs)
            if rob is None or lo > rob[0]:
                rob = (lo, x, y, brs)
    return opt, rob


def indifference(K, delta=F(0)):
    """第 5 问的最优形状：P(你的报价 < c) = min(1, K/(100 − c))（c ≥ 1），所以 0 上有 K/99 的概率，
    对手报 1 到 100 − K 都得 K。delta > 0 时 c ≥ 2 改用 (1 − delta)K，让“报 1”成为对手唯一的最优报价。"""
    K = F(K)
    G = {0: F(0)}
    for c in range(1, V + 2):
        k = K if c == 1 else K * (1 - delta)            # c ≥ 2 时用略小的 K，对手报 c ≥ 2 严格不如报 1
        g = min(F(1), k / (V - c)) if c < V else F(1)
        G[c] = max(g, G[c - 1])
    dist = {x: G[x + 1] - G[x] for x in range(0, V + 1) if G[x + 1] - G[x] > 0}
    return dist


def commit_bound(K):
    """上界的离散公式（对手报 1）：U(K) = Σ_{c=2}^{100} [min(1, K/(100 − c)) − K/99]，c = 100 时 min 取 1。"""
    K = F(K)
    return sum((min(F(1), K / (V - c)) if c < V else F(1)) - K / 99 for c in range(2, V + 1))


def stackelberg_lp(tie="you"):
    """线性规划验证第 5 问：对每个“对手的最优报价”c*，在“c* 是最优反应”的约束下最大化你的收益，再取最大。"""
    import numpy as np
    from scipy.optimize import linprog
    X = list(range(0, V + 1))
    U = np.array([[you(x, c, tie) for c in BIDS] for x in X], float)
    O = np.array([[opp(x, c, tie) for c in BIDS] for x in X], float)
    best = (-1, None, None)
    for j, cs in enumerate(BIDS):
        A = [-(O[:, j] - O[:, k]) for k in range(len(BIDS)) if k != j]
        r = linprog(-U[:, j], A_ub=np.array(A), b_ub=np.zeros(len(A)), A_eq=np.ones((1, len(X))), b_eq=[1],
                    bounds=[(0, None)] * len(X), method="highs")
        if r.status == 0 and -r.fun > best[0]:
            best = (-r.fun, cs, r.x)
    return best


# ---------- 第 6 到 9 问 ----------

def vs_uniform(lo, hi, k=1):
    """k 个对手各自独立报 U(lo, hi)（整数）。你报 a 的收益 (100 − a)·P(每个对手 ≤ a)，同价你赢。
    返回 (最优报价, 期望收益)。"""
    best = None
    for a in range(0, V + 1):
        p = F(min(max(a - lo + 1, 0), hi - lo + 1), hi - lo + 1) ** k
        val = (V - a) * p
        if best is None or val > best[1]:
            best = (a, val)
    return best


def informed(n, bid, strict=False):
    """对手先看到 n 枚硬币（h 个正面），他眼里奖品值 e = 100 + h − n/2。
    他知道你报 bid：e − (bid + 1) ≥ 0（strict=True 时要 > 0）就报 bid + 1 抢走，否则让你赢。
    返回你的期望收益 E[(e − bid)·1{你赢}]。"""
    tot = F(0)
    for h in range(n + 1):
        e = V + F(2 * h - n, 2)
        grab = e - (bid + 1) > 0 if strict else e - (bid + 1) >= 0
        if not grab:
            tot += comb(n, h) * (e - bid)
    return tot / 2 ** n


def informed_best(n, strict=False):
    """知道你报价的知情对手：所有报价里你的最好期望收益，以及达到它的最高报价。"""
    vals = {b: informed(n, b, strict) for b in range(0, V + 1)}
    m = max(vals.values())
    return max(b for b in vals if vals[b] == m), m


def smallest_n(limit=400):
    """你报 99、对手看到 n 枚：第一次 EV ≤ 0 的 n，第一次 EV < 0 的 n，以及从哪个 n 起一直为负。"""
    ev = {n: informed(n, 99) for n in range(1, limit + 1)}
    first_le = min(n for n in ev if ev[n] <= 0)
    first_lt = min(n for n in ev if ev[n] < 0)
    always = min(n for n in ev if all(ev[m] < 0 for m in range(n, limit + 1)))
    return first_le, first_lt, always


# ---------- 拓展 ----------

def k_opponents(k):
    """拓展 1：k 个对手各自 U(1, 100)。返回 (整数最优报价, 期望收益, 连续公式的报价 100k/(k+1), 连续公式的收益 100 k^k/(k+1)^(k+1))。"""
    a, v = vs_uniform(1, 100, k)
    return a, v, F(100 * k, k + 1), F(100 * k ** k, (k + 1) ** (k + 1))


def commit_bound_opp(K):
    """拓展 2（同价对手赢）的上界：你以 K/100 报 0，P(你的报价 ≤ c) = min(1, K/(100 − c))，
    对手报 0 时你的收益 = Σ_{m=1}^{99} min(1, K/m) − 99K/100。"""
    K = F(K)
    return sum(min(F(1), K / m) for m in range(1, V)) - 99 * K / 100
