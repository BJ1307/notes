"""在线销售：N 名客户依次报价，看到报价立刻决定接受或拒绝。
约束：任意连续 3 人最多成交 2 次，任意连续 10 人最多成交 5 次。得分 = 总收入 / N。

状态 s 是“最近 9 个人有没有成交”的 9 位二进制数（最低位是上一个人）。
接受当前这个人合法，当且仅当：最近 2 人里最多成交 1 次，最近 9 人里最多成交 4 次。
"""
from collections import deque

import numpy as np
from scipy.stats import norm

MASK = (1 << 9) - 1


def _pop(x):
    return bin(x).count("1")


def can_accept(s):
    """接受当前客户以后，连续 3 人和连续 10 人的上限都不超。"""
    return _pop(s & 3) <= 1 and _pop(s) <= 4


def build_states():
    """从“谁都没成交”出发，广度优先找出所有到得了的状态（共 264 个）。"""
    seen, order, q = {0: 0}, [0], deque([0])
    while q:
        s = q.popleft()
        nxt = [(s << 1) & MASK] + ([((s << 1) | 1) & MASK] if can_accept(s) else [])
        for t in nxt:
            if t not in seen:
                seen[t] = len(order); order.append(t); q.append(t)
    states = np.array(order)
    idx0 = np.array([seen[(s << 1) & MASK] for s in order])                       # 拒绝后的状态
    ok = np.array([can_accept(s) for s in order])
    idx1 = np.array([seen[((s << 1) | 1) & MASK] if can_accept(s) else 0 for s in order])  # 接受后的状态
    return states, seen, idx0, idx1, ok


STATES, INDEX, IDX0, IDX1, OK = build_states()


# ---------- 客户的报价：不同 community 的风格 ----------
def community(kind, n, rng):
    """几种报价风格。scale 随机，让不同 community 的价格水平差别很大。"""
    scale = float(np.exp(rng.uniform(np.log(5), np.log(500))))
    if kind == "独立·对数正态":
        x = rng.lognormal(0, 0.5, n)
    elif kind == "独立·均匀":
        x = rng.uniform(0, 2, n)
    elif kind == "独立·多数低价偶尔高价":
        x = np.where(rng.random(n) < 0.2, rng.normal(3, 0.3, n), rng.normal(1, 0.1, n))
    elif kind == "独立·长尾":
        x = rng.pareto(2.5, n) + 0.3
    elif kind.startswith("AR φ="):
        x = np.exp(_ar(n, float(kind[5:]), 0.5, rng))
    elif kind == "相关·AR(1) φ=0.9":
        x = np.exp(_ar(n, 0.9, 0.5, rng))
    elif kind == "相关·AR(1) φ=0.98":
        x = np.exp(_ar(n, 0.98, 0.5, rng))
    elif kind == "相关·周期波动":
        t = np.arange(n)
        x = np.exp(0.6 * np.sin(2 * np.pi * t / rng.uniform(20, 60) + rng.uniform(0, 6.3)) + rng.normal(0, 0.15, n))
    elif kind == "相关·慢慢涨价":
        x = np.exp(np.linspace(0, 0.8, n) + _ar(n, 0.8, 0.3, rng))
    else:
        raise ValueError(kind)
    return np.maximum(x, 1e-6) * scale


def _ar(n, phi, sd, rng):
    """平稳的 AR(1)：x_t = φ x_{t-1} + ε_t，整体标准差为 sd。"""
    eps = rng.normal(0, sd * np.sqrt(1 - phi ** 2), n)
    x = np.empty(n)
    x[0] = rng.normal(0, sd)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    return x


KINDS = ["独立·对数正态", "独立·均匀", "独立·多数低价偶尔高价", "独立·长尾",
         "相关·AR(1) φ=0.9", "相关·AR(1) φ=0.98", "相关·周期波动", "相关·慢慢涨价"]


# ---------- 上限：事后知道全部报价时的最优 ----------
def oracle(prices):
    """离线动态规划：V_t(s) = max(拒绝, 接受)。返回最优总收入。"""
    V = np.zeros(len(STATES))
    for p in prices[::-1]:
        V = np.maximum(V[IDX0], np.where(OK, p + V[IDX1], -np.inf))
    return V[INDEX[0]]


# ---------- 门槛表：报价独立同分布时 ----------
def iid_thresholds(sample, horizon):
    """用样本（经验分布）倒推 horizon 步。返回 c[k, s]：还剩 k+1 人时、状态 s 的接受门槛。
    V_t(s) = V_{t+1}(拒绝后) + 1[可接受] · E[(X - c)^+]，c = V_{t+1}(拒绝后) - V_{t+1}(接受后)。"""
    x = np.sort(np.asarray(sample, float))
    tail = np.concatenate([np.cumsum(x[::-1])[::-1], [0.0]])     # tail[i] = x[i:] 的和
    n = len(x)
    V = np.zeros(len(STATES))
    c = np.empty((horizon, len(STATES)))
    for k in range(horizon):
        cost = V[IDX0] - V[IDX1]                                   # 用掉一个名额的机会成本
        i = np.searchsorted(x, cost, side="right")
        gain = (tail[i] - cost * (n - i)) / n                      # E[(X - cost)^+]
        c[k] = np.where(OK, cost, np.inf)
        V = V[IDX0] + np.where(OK, gain, 0.0)
    return c


# ---------- 门槛表：报价有时间相关性时（对数价格的 AR(1)） ----------
def fit_ar(logp):
    """最小二乘拟合 x_t = μ + φ (x_{t-1} - μ) + ε。"""
    x0, x1 = logp[:-1], logp[1:]
    phi = np.clip(np.cov(x0, x1)[0, 1] / max(np.var(x0, ddof=1), 1e-12), 0.0, 0.995)
    mu = logp.mean()
    resid = x1 - mu - phi * (x0 - mu)
    return mu, phi, max(resid.std(), 1e-6)


def ar_tables(mu, phi, sig, horizon, K=41, lo=None, hi=None):
    """把对数价格离散成 K 个格点（Tauchen 方法），倒推 horizon 步。
    格点覆盖 μ ± 4.5 倍平稳标准差，并且至少覆盖 [lo, hi]（已经见过的价格范围）。
    返回格点 g 和 D[k, s, j]：还剩 k+1 人、状态 s、当前价格在格点 j 时，接受的门槛。"""
    sx = sig / np.sqrt(1 - phi ** 2)
    a, b = mu - 4.5 * sx, mu + 4.5 * sx
    if lo is not None:
        a, b = min(a, lo - 0.5 * sx), max(b, hi + 0.5 * sx)
    g = np.linspace(a, b, K)
    h = g[1] - g[0]
    m = mu + phi * (g - mu)                                        # 下一期对数价格的条件均值
    up = norm.cdf((g[None, :] + h / 2 - m[:, None]) / sig)
    lo = norm.cdf((g[None, :] - h / 2 - m[:, None]) / sig)
    up[:, -1], lo[:, 0] = 1.0, 0.0
    P = up - lo                                                    # P[j, j']：从格点 j 走到 j'
    price = np.exp(g)
    U = np.zeros((len(STATES), K))                                 # U(s, j)：看到价格 j 之前的价值
    D = np.empty((horizon, len(STATES), K), dtype=np.float32)
    for k in range(horizon):
        W = U @ P.T                                                # W(s, j) = E[下一步的 U | 现在在 j]
        cost = W[IDX0] - W[IDX1]
        D[k] = np.where(OK[:, None], cost, np.inf)
        U = np.maximum(W[IDX0], np.where(OK[:, None], price[None, :] + W[IDX1], -np.inf))
    return g, D


# ---------- 在线的 bot ----------
class Bot:
    """mode："greedy" 能卖就卖；"median" 高于已见报价的中位数才卖；
    "iid" 经验分布 + 门槛表；"ar" 对数价格 AR(1) + 门槛表；"auto" 看相关性决定用哪个。"""

    def __init__(self, n, mode="auto", warm=8, H=300):
        self.n, self.mode, self.warm, self.H = n, mode, warm, H
        self.t, self.s, self.seen = 0, 0, []
        self.table, self.built_at, self.kind = None, 0, None
        self.log = []                                              # 每一步：(状态, 门槛, 是否接受)

    def _rebuild(self):
        p = np.array(self.seen)
        left = self.n - self.t + 1                                 # 还剩几个人（包括当前这一个）
        use_ar = self.mode == "ar"
        if self.mode == "auto" and len(p) >= 20:
            lp = np.log(p)
            r = np.corrcoef(lp[:-1], lp[1:])[0, 1]
            use_ar = r > 2 / np.sqrt(len(p))                       # 一阶自相关显著为正
        if use_ar:
            lp = np.log(p)
            mu, phi, sig = fit_ar(lp)
            self.kind, self.table = "ar", ar_tables(mu, phi, sig, left, lo=lp.min(), hi=lp.max())  # 价格持续性强时门槛收敛很慢，必须倒推到底
        else:
            self.kind, self.table = "iid", iid_thresholds(p, min(left, self.H))                    # 独立时门槛很快就不变了，倒推 H 步就够
        self.built_at = self.t

    def decide(self, price):
        self.seen.append(price)
        self.t += 1
        si = INDEX[self.s]
        accept, cut = False, np.inf
        if OK[si]:
            if self.mode == "greedy":
                cut = 0.0
            elif self.mode == "median" or self.t <= self.warm:
                cut = np.median(self.seen)
            else:
                if self.table is None or self.t >= 2 * max(self.built_at, self.warm // 2):
                    self._rebuild()                                # 在 8、16、32…… 人时重算
                k = self.n - self.t                                # 还剩 k+1 人
                if self.kind == "iid":
                    k = min(k, self.H - 1)                         # 离结束很远时门槛已不再变
                    cut = self.table[k][si]
                else:
                    g, D = self.table
                    cut = np.interp(np.log(price), g, D[k][si])    # 在相邻格点之间线性插值
            accept = price >= cut
        self.log.append((self.s, cut, accept))
        self.s = ((self.s << 1) | int(accept)) & MASK
        return accept


def run(prices, mode, bot=None):
    bot = bot or Bot(len(prices), mode)
    take = np.array([bot.decide(p) for p in prices])
    assert valid(take)
    return prices[take].sum(), take


def valid(take):
    """检查成交序列满足两条滑动窗口约束。"""
    c = np.concatenate([[0], np.cumsum(take)])
    w3 = c[3:] - c[:-3] if len(take) >= 3 else c[-1:]
    w10 = c[10:] - c[:-10] if len(take) >= 10 else c[-1:]
    return (w3 <= 2).all() and (w10 <= 5).all()


# ---------- 拓展 ----------

def run_bot(bot, p):
    """让一个 bot 按顺序看完报价，返回成交总额。"""
    return float(np.asarray(p)[np.array([bot.decide(v) for v in p])].sum())


def regime_community(n, factor, rng, sigma=0.5):
    """拓展 2：报价独立、对数正态，但在一半人数处价格水平乘以 factor。"""
    p = rng.lognormal(0, sigma, n)
    p[n // 2:] *= factor
    return p


def window_bot(n, window=200, every=50):
    """拓展 2：考场版的变体：只用最近 window 个报价，每 every 人重算一次门槛表。"""
    import selling_exam as E

    class WBot(E.Bot):
        def decide(self, price):
            self.seen.append(price); self.t += 1
            if not E.ok(self.s):
                a = False
            elif self.t <= 8:
                a = price >= np.median(self.seen)
            else:
                if self.c is None or self.t % every == 0:
                    full = self.seen
                    self.seen = full[-window:]
                    lp = np.log(self.seen)
                    r = np.corrcoef(lp[:-1], lp[1:])[0, 1]
                    self.mode = "fill" if r > 0.7 else "iid"
                    self.c = self.thresholds(min(self.n - self.t + 1, 300))
                    self.seen = full
                k = min(self.n - self.t, len(self.c) - 1)
                a = True if self.mode == "fill" else price >= self.c[k][self.s]
            self.s = ((self.s << 1) | int(a)) & 511
            return a
    return WBot(n)
