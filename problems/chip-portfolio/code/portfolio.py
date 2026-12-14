"""筹码投资组合（Jane Street onsite）：四问的状态表、对数财富期望、整数最优仓位。

记号：每个产品有价格 p 和每个状态下的支付 X(s)。买 n 份（n < 0 表示卖出）后，
    剩余现金 cash = W0 - Σ n·p        （卖出收到的钱也算进现金）
    结算后财富 W(s) = cash + Σ n·X(s) = W0 + Σ n·(X(s) - p)
约束：cash ≥ 0（不能花比手里更多的钱）；W(s) > 0（任何结果都不能破产，否则 ln 无意义）；n 为整数。
允许借钱 = 允许卖出无风险产品（收 19，到期付 20），这时现金约束仍然要满足。
目标：最大化 E[ln W]（每轮独立、资金滚动，对数效用逐轮最优，见讲义第 5 节）。
"""
import itertools
from fractions import Fraction as Fr

import numpy as np

R = 20 / 19                                    # 无风险产品的毛回报


def dist_die(k):
    return [(v, Fr(1, k)) for v in range(1, k + 1)]


def dist_median3_d4():
    """三个独立 d4 的中位数：P(M ≤ m) = 3F²(1 − F) + F³，F = m/4。"""
    cdf = [Fr(0)] + [3 * Fr(m, 4) ** 2 * (1 - Fr(m, 4)) + Fr(m, 4) ** 3 for m in range(1, 5)]
    return [(m, cdf[m] - cdf[m - 1]) for m in range(1, 5)]


def median3_brute():
    """用 64 种结果直接数一遍，检查上面的公式。"""
    cnt = {m: 0 for m in range(1, 5)}
    for a, b, c in itertools.product(range(1, 5), repeat=3):
        cnt[sorted((a, b, c))[1]] += 1
    return {m: Fr(v, 64) for m, v in cnt.items()}


# 每一问：产品名、价格、以及“随机源 → 各产品支付”的函数
SOURCES = {
    "coin": [(0, Fr(1, 2)), (1, Fr(1, 2))],
    "d4": dist_die(4),
    "d6": dist_die(6),
    "M": dist_median3_d4(),
    "X": dist_die(6),
    "d8": dist_die(8),
}
PRODUCTS = {   # 名字: (价格, 用到的随机源, 支付函数)
    "coin": (0.48, "coin", lambda v: v),
    "d4": (2.25, "d4", lambda v: v),
    "d6": (3.75, "d6", lambda v: v),
    "rf": (19.0, None, lambda v: 20),
    "M": (2.2, "M", lambda v: v),
    "ins": (1.0, "M", lambda v: 6.4 if v == 1 else 0.0),
    "X": (3.2, "X", lambda v: v),
    "X2": (15.5, "X", lambda v: v * v),
    # 另一份面经（英文 Excel 版）的价格
    "v_d6": (3.25, "d6", lambda v: v),
    "v_d8": (3.75, "d8", lambda v: v),
    "v_X": (3.75, "X", lambda v: v),
    "v_X2": (15.6, "X", lambda v: v * v),
}
QUESTIONS = {1: ["coin", "d4", "d6", "rf"], 2: ["M", "ins", "rf"], 3: ["X", "X2", "rf"],
             4: ["coin", "d4", "d6", "rf", "M", "ins", "X", "X2"]}
VARIANT = {1: ["v_d6", "v_d8", "rf"], 2: ["M", "ins", "rf"], 3: ["v_X", "v_X2", "rf"]}   # 英文版的三轮


def table(names):
    """状态表：每一行是一种联合结果，返回 (概率向量, 支付矩阵, 价格向量)。"""
    srcs = sorted({PRODUCTS[n][1] for n in names if PRODUCTS[n][1]})
    probs, pays = [], []
    for combo in itertools.product(*[SOURCES[s] for s in srcs]):
        val = {s: v for s, (v, _) in zip(srcs, combo)}
        probs.append(float(np.prod([float(p) for _, p in combo])))
        pays.append([PRODUCTS[n][2](val.get(PRODUCTS[n][1])) for n in names])
    return np.array(probs), np.array(pays, float), np.array([PRODUCTS[n][0] for n in names])


def wealth(n, W0, pay, price):
    return W0 + (pay - price) @ np.asarray(n, float)


def elog(n, W0, prob, pay, price):
    w = wealth(n, W0, pay, price)
    return -np.inf if w.min() <= 0 else float(prob @ np.log(w))


def kelly_approx(names, W0):
    """二阶近似：n ≈ W0·R·Σ⁻¹μ，μ 是扣掉资金成本后的期望超额支付（只对有风险的产品）。"""
    prob, pay, price = table(names)
    risky = [i for i, n in enumerate(names) if n != "rf"]
    Y = pay[:, risky] - price[risky] * R
    mu = prob @ Y
    C = (Y - mu).T @ ((Y - mu) * prob[:, None])
    return dict(zip([names[i] for i in risky], W0 * R * np.linalg.solve(C, mu)))


def best_integer(names, W0, center, radius, borrow=True, chunk=8000):
    """在 center 附近的整数盒子里穷举，返回 E[ln W] 最大的整数仓位。
    现金约束 cash ≥ 0 始终要满足；borrow=False 时还要求无风险产品不能卖出（rf ≥ 0）。"""
    prob, pay, price = table(names)
    grids = [np.arange(int(np.floor(c)) - r, int(np.floor(c)) + r + 2) for c, r in zip(center, radius)]
    if "rf" in names and not borrow:
        k = names.index("rf")
        grids[k] = grids[k][grids[k] >= 0]
    combos = np.array(np.meshgrid(*grids, indexing="ij")).reshape(len(names), -1).T
    G = pay - price
    best = (-np.inf, None)
    for s in range(0, len(combos), chunk):
        C = combos[s:s + chunk]
        C = C[W0 - C @ price >= -1e-9]
        if not len(C):
            continue
        Wm = W0 + C @ G.T
        ok = Wm.min(1) > 0
        if ok.any():
            v = np.log(Wm[ok]) @ prob
            j = v.argmax()
            if v[j] > best[0]:
                best = (v[j], C[ok][j])
    return best[1], best[0]


def polish(names, W0, n, borrow=True):
    """从一个整数解出发做局部搜索：任一坐标或任两个坐标同时改 ±1、±2，有改进就走，直到不再改进。"""
    prob, pay, price = table(names)
    G = pay - price
    k = len(names)
    moves = []
    for i in range(k):
        for d in (-2, -1, 1, 2):
            e = np.zeros(k, int); e[i] = d; moves.append(e)
    for i, j in itertools.combinations(range(k), 2):
        for di, dj in itertools.product((-2, -1, 1, 2), repeat=2):
            e = np.zeros(k, int); e[i] = di; e[j] = dj; moves.append(e)
    moves = np.array(moves)
    rf = names.index("rf") if "rf" in names else None
    n = np.asarray(n, int)
    cur = elog(n, W0, prob, pay, price)
    while True:
        C = n + moves
        ok = W0 - C @ price >= -1e-9
        if rf is not None and not borrow:
            ok &= C[:, rf] >= 0
        Wm = W0 + C @ G.T
        ok &= Wm.min(1) > 0
        v = np.full(len(C), -np.inf)
        v[ok] = np.log(Wm[ok]) @ prob
        j = v.argmax()
        if v[j] <= cur + 1e-12:
            return n, cur
        n, cur = C[j], v[j]


def continuous(names, W0, borrow=True):
    """连续松弛：无风险产品可以买小数份，剩余现金全部放进去。返回各产品份数和确定性等价。"""
    from scipy.optimize import minimize
    prob, pay, price = table(names)
    risky = [i for i, n in enumerate(names) if n != "rf"]
    Y = pay[:, risky] - price[risky] * R
    f = lambda n: -prob @ np.log(np.maximum(W0 * R + Y @ n, 1e-12))           # noqa: E731
    g = lambda n: -((prob / (W0 * R + Y @ n)) @ Y)                             # noqa: E731
    cons = [{"type": "ineq", "fun": lambda n: (W0 * R + Y @ n).min() - 1e-6}]
    if not borrow:
        cons.append({"type": "ineq", "fun": lambda n: W0 - price[risky] @ n})
    r = minimize(f, np.zeros(len(risky)), jac=g, constraints=cons, method="SLSQP",
                 options={"maxiter": 5000, "ftol": 1e-14})
    out = np.zeros(len(names))
    out[risky] = r.x
    if "rf" in names:
        out[names.index("rf")] = (W0 - price[risky] @ r.x) / 19
    return out, float(np.exp(-r.fun))


def solve(q, W0, borrow=True, radius=None, names=None):
    names = names or QUESTIONS[q]
    x, ce_cont = continuous(names, W0, borrow)
    radius = radius or [3] * len(names)
    n, v = best_integer(names, W0, x, radius, borrow)
    n, v = polish(names, W0, n, borrow)
    prob, pay, price = table(names)
    w = wealth(n, W0, pay, price)
    return dict(names=names, n=n.astype(int), cash=W0 - price @ n, ce=float(np.exp(v)), ce_cont=ce_cont, cont=x,
                ew=float(prob @ w), wmin=float(w.min()))


# ---------- 拓展 ----------

def fractional_kelly(names, W0, fracs):
    """拓展 1：把连续 Kelly 仓位乘以 f（剩下的钱进出无风险，可以借），
    返回每个 f 的增长率 E[ln W] − ln(W0·R)、确定性等价和最坏财富。"""
    prob, pay, price = table(names)
    risky = [i for i, n in enumerate(names) if n != "rf"]
    Y = pay[:, risky] - price[risky] * R
    x, _ = continuous(names, W0, True)
    star = x[risky]
    out = []
    for f in fracs:
        w = W0 * R + Y @ (f * star)
        g = -np.inf if w.min() <= 0 else float(prob @ np.log(w)) - np.log(W0 * R)
        out.append((f, g, float(np.exp(g) * W0 * R) if np.isfinite(g) else 0.0, float(w.min())))
    return out
