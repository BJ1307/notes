"""一百张空白卡片（第 144 题）。你在每张卡上写一个正整数；对方看过以后洗牌，猜最上面那张写的数，
猜中就拿走那个数的钱。你要让对方的期望收益最小。

对方猜 v 的期望 = v × (写着 v 的卡片数 n_v) / 100，他会挑最大的那个。
所以要让 max_v v·n_v 最小：如果每个 v·n_v ≤ c，那么 n_v ≤ ⌊c/v⌋，最多能写 D(c) = Σ_v ⌊c/v⌋ 张。"""
from math import log


def D(c):
    """除数和函数：Σ_{v=1}^{c} ⌊c/v⌋（也等于 1 到 c 每个数的因数个数之和）。"""
    return sum(c // v for v in range(1, c + 1))


def best_c(N=100):
    """最小的 c 使 D(c) ≥ N：对方的期望最小就是 c/N。"""
    c = 1
    while D(c) < N:
        c += 1
    return c


def construct(N=100):
    """写法：写 v 的卡片 ⌊c/v⌋ 张（v = 1, …, c），多出来的从写 1 的卡里拿掉。返回 {数: 张数}。"""
    c = best_c(N)
    cards = {v: c // v for v in range(1, c + 1)}
    cards[1] -= sum(cards.values()) - N
    return cards


def guesser(cards):
    """对方看到卡片后：每个数的期望收益，以及最好的猜法和期望。"""
    N = sum(cards.values())
    ev = {v: v * n / N for v, n in cards.items() if n > 0}
    best = max(ev.values())
    return best, sorted(v for v in ev if abs(ev[v] - best) < 1e-12), ev


def brute_min_max(N, vmax=None):
    """小 N 时的暴力核对：对每个 c 判断能不能写出 N 张 v·n_v ≤ c 的卡（各个数独立，所以就是 D(c) ≥ N）。
    这里换一种方式：动态规划“用数 1..vmax、每个数的张数 ≤ ⌊c/v⌋，能否凑出正好 N 张”。"""
    vmax = vmax or N
    c = 1
    while True:
        reach = {0}
        for v in range(1, vmax + 1):
            cap = c // v
            reach = {r + k for r in reach for k in range(cap + 1) if r + k <= N}
        if N in reach:
            return c
        c += 1


def approx_c(N):
    """近似：D(c) ≈ c ln c + (2γ − 1)c，解 D(c) = N。"""
    g = 0.5772156649
    lo, hi = 1.0, float(N)
    for _ in range(100):
        mid = (lo + hi) / 2
        if mid * log(mid) + (2 * g - 1) * mid < N:
            lo = mid
        else:
            hi = mid
    return hi


# ---------- 另一份面经：只能写 1 到 5，张数随便，每印一张卡付钱 ----------

def five_no_cost():
    """不付印刷费：张数和数成反比，60:30:20:15:12（共 137 张），对方猜什么都得 60/137 = 1/H₅。"""
    from fractions import Fraction as Fr
    counts = {v: 60 // v for v in range(1, 6)}
    return counts, Fr(60, sum(counts.values()))


def five_with_cost(cost=0.01, games=1, nmax=2000):
    """每张卡付 cost，游戏玩 games 次。总成本 = games × (c/N) + cost × N，c 是 N 张卡时最小的“数 × 张数”上限。
    返回 (总成本, 张数 N, 上限 c, {数: 张数})。"""
    best = None
    c = 0
    for N in range(1, nmax + 1):
        while sum(c // v for v in range(1, 6)) < N:
            c += 1
        total = games * c / N + cost * N
        if best is None or total < best[0] - 1e-12:
            deck = {v: c // v for v in range(1, 6)}
            extra = sum(deck.values()) - N                 # 多出来的从写 1 的卡里拿掉
            deck[1] -= extra
            best = (total, N, c, {v: n for v, n in deck.items() if n > 0})
    return best


# ---------- 拓展 ----------

def hidden_random_deck(K):
    """拓展 1：对方看不到卡片。每张卡独立地按 P(v) ∝ 1/v（v = 1..K）抽一个数写上。
    最上面那张写 v 的概率就是 P(v)，所以对方猜 v 的期望是 v·P(v) = 1/H_K，猜什么都一样。"""
    from fractions import Fraction as Fr
    H = sum(Fr(1, v) for v in range(1, K + 1))
    return 1 / H


def capped_c(m, N=100):
    """拓展 2：只能写 1 到 m。最小的上限 c 使 Σ_{v ≤ m} ⌊c/v⌋ ≥ N；对方的最小期望是 c/N。"""
    c = 1
    while sum(c // v for v in range(1, m + 1)) < N:
        c += 1
    return c
