"""骰子做市 + 80 个筹码（40 个锁住）和一枚特殊筹码。

第一部分：对一个骰子做市。三种情形：公平骰子；偏向某个范围的骰子；对方以固定概率随机选边（不看价格）。
第二部分（本页的重构）：
- 80 个筹码分成两堆，各 40。锁住的一堆不能用；另一堆（活动的）用来做市。
- 每一轮选一种 market、决定拿多少筹码 s 出来（0 ≤ s ≤ 活动的筹码 x）：
    公平的（掷硬币）：一半概率 +s、一半概率 −s；
    关于世界的事实：对方可能比你懂，平均对你不利（本页用 45% 赢）；
    你知道得更多的：平均对你有利（本页用 60% 赢）。
- 特殊筹码只能用一次，两个选项：
    加倍：活动的那堆翻倍，同时放弃锁住的那堆，游戏继续；
    解锁：把锁住的那堆拿回来，游戏结束。
  到最后都没用，结束时两堆都归你（这时用不用“加倍”取决于哪个大：x + 40 还是 2x）。
"""
from fractions import Fraction as Fr
from math import log

import numpy as np

# ---------------- 第一部分：骰子做市 ----------------

FACES = range(1, 7)


def die_mean(probs):
    return sum(f * p for f, p in zip(FACES, probs))


BIASED = [Fr(1, 9)] * 3 + [Fr(2, 9)] * 3          # 4、5、6 的概率是 1、2、3 的两倍


def mm_ev(q_buy, bid, ask, mu):
    """对方以概率 q_buy 在 ask 买、否则在 bid 卖（不看价格）：做市的人的期望。"""
    return q_buy * (ask - mu) + (1 - q_buy) * (mu - bid)


def mm_ev_width(q_buy, ask, width, mu):
    """宽度固定为 width 时：(2q − 1)(ask − μ) + (1 − q) width，q > 1/2 时随 ask 线性增长。"""
    return (2 * q_buy - 1) * (ask - mu) + (1 - q_buy) * width


def max_fee(q_buy, mu, lo=1, hi=6):
    """报价只能在 [lo, hi] 里时，对方最多能从你身上赚多少：ask = hi、bid = lo。"""
    return q_buy * (hi - mu) + (1 - q_buy) * (mu - lo)


# ---------------- 第二部分：两堆筹码和特殊筹码 ----------------

LOCK = 40
MARKETS = {"公平": 0.5, "事实": 0.45, "信息": 0.6}


def util(w, kind):
    w = np.asarray(w, dtype=float)
    if kind == "linear":
        return w
    with np.errstate(divide="ignore"):
        return np.where(w > 0, np.log(np.maximum(w, 1e-300)), -1e9)


def solve(R=5, kind="log", xmax=400, markets=MARKETS):
    """动态规划。返回 (C, W, polC, polW)：
    C[t][x]：还剩 t 轮、特殊筹码还在、活动 x 个筹码时的最优期望效用；
    W[t][x]：已经加倍（没有锁住的那堆、也没有特殊筹码）时的最优期望效用；
    polC[t][x] = (动作, market, s)，动作是 '解锁'、'加倍' 或 '做市'。"""
    xs = np.arange(xmax + 1)
    W = [util(xs, kind)]
    C = [util(np.maximum(xs + LOCK, 2 * xs), kind)]
    polW, polC = [None], [None]
    S = xs[None, :]                                        # 所有可能的下注额
    X = xs[:, None]
    for t in range(1, R + 1):
        newW, newC = np.empty(xmax + 1), np.empty(xmax + 1)
        pW, pC = [None] * (xmax + 1), [None] * (xmax + 1)
        best_play_W = np.full(xmax + 1, -np.inf); arg_W = [None] * (xmax + 1)
        best_play_C = np.full(xmax + 1, -np.inf); arg_C = [None] * (xmax + 1)
        up = np.minimum(X + S, xmax); down = X - S
        ok = down >= 0
        for m, p in markets.items():
            for V, best, arg in ((W[-1], best_play_W, arg_W), (C[-1], best_play_C, arg_C)):
                val = np.where(ok, p * V[up] + (1 - p) * V[np.maximum(down, 0)], -np.inf)
                j = val.argmax(axis=1)
                v = val[xs, j]
                better = v > best + 1e-12
                for x in np.nonzero(better)[0]:
                    best[x] = v[x]; arg[x] = (m, int(j[x]))
        for x in xs:
            newW[x] = best_play_W[x]; pW[x] = ("做市",) + arg_W[x]
        for x in xs:
            opts = [(float(util(x + LOCK, kind)), ("解锁", None, 0)),
                    (float(newW[min(2 * x, xmax)]), ("加倍", None, 0)),
                    (best_play_C[x], ("做市",) + arg_C[x])]
            v, a = max(opts, key=lambda o: o[0] + (1e-12 if o[1][0] == "做市" else 0))
            newC[x] = v; pC[x] = a
        W.append(newW); C.append(newC); polW.append(pW); polC.append(pC)
    return C, W, polC, polW


def ce(v, kind):
    """把期望效用换回“等价的确定筹码数”。"""
    return v if kind == "linear" else float(np.exp(v))


def simulate(R=5, kind="log", games=20000, seed=1, xmax=400):
    C, W, polC, polW = solve(R, kind, xmax)
    rng = np.random.default_rng(seed)
    out = np.empty(games)
    for g in range(games):
        x, chip, t = LOCK, True, R
        final = None
        while t > 0:
            if chip:
                a, m, s = polC[t][x]
                if a == "解锁":
                    final = x + LOCK; break
                if a == "加倍":
                    x, chip = min(2 * x, xmax), False
                    a, m, s = polW[t][x]
            else:
                a, m, s = polW[t][x]
            x = x + s if rng.random() < MARKETS[m] else x - s
            x = min(x, xmax); t -= 1
        if final is None:
            final = max(x + LOCK, 2 * x) if chip else x
        out[g] = final
    return out


def linear_all_in(R, p):
    """风险中性、每轮全押信息 market、最后 x > 40 才加倍的期望：p^R · 2 · 40 · 2^R + (1 − p^R) · 40。"""
    return p ** R * 2 * LOCK * 2 ** R + (1 - p ** R) * LOCK


if __name__ == "__main__":
    print("公平骰子", die_mean([Fr(1, 6)] * 6), " 偏向 4–6 的骰子", die_mean(BIASED))
    print("对方 2/3 买、报 100 @ 102：", float(mm_ev(Fr(2, 3), 100, 102, Fr(7, 2))))
    print("报价限制在 1 到 6 时最多收：", float(max_fee(Fr(2, 3), Fr(7, 2))))
    for kind in ("log", "linear"):
        C, W, polC, polW = solve(5, kind, 400 if kind == "log" else 2600)
        print(kind, "第一步", polC[5][40], " 等价确定筹码", round(ce(C[5][40], kind), 2))
    print("全押 + 最后加倍（风险中性，5 轮）", linear_all_in(5, 0.6))
