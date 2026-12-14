"""第 76 题：微观结构交易信号；只有一个资产的逐笔订单数据时，能做出哪些影响交易的东西。

模拟器（一个最小的"排队模型"，思路来自 Cont 和 de Larrard）：
  价格以 tick 为单位；买一价 b，卖一价 b + 1（买卖价差固定 1 个 tick）；只跟踪买一、卖一两个队列的数量 Qb、Qa。
  每个事件用 6 个均匀随机数 u0..u5：
    u0 < 0.40   限价单：u1 < 0.5 加到买一，否则加到卖一；数量 1 + ⌊3·u3⌋
    u0 < 0.75   撤单：u1 < 0.5 撤买一，否则撤卖一；数量 1 + ⌊3·u3⌋（最多撤光）
    否则        市价单：以概率 RHO（u1 < RHO）和上一笔市价单同方向，否则 u2 决定方向；数量 1 + ⌊5·u3⌋
  某一侧被吃光或撤光 → 价格往那一侧移动 1 个 tick，两个队列重新抽：1 + ⌊8·u4⌋、1 + ⌊8·u5⌋。
  市价单的方向有持续性（大单被拆成很多小单陆续下），这是"交易方向自相关"的来源。

信号（每个事件之后计算）：
  imbalance   Qb / (Qb + Qa) − 1/2；微观价格（book pressure）= 买一 + 价差 × Qb/(Qb+Qa)
  flow        交易方向的指数加权和 z_t = 0.9 z_{t−1} + 方向_t × 数量_t（没交易时方向为 0）
  ofi         最近 K 个事件的订单流失衡（Cont、Kukanov、Stoikov 2014）之和
目标：H 个事件之后中间价的变化（单位 tick）。
随机数用 splitmix64，C++ 版本逐个事件相同。
"""
import numpy as np

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)

P_LIMIT, P_CANCEL = 0.40, 0.75          # u0 的两个分界点
RHO = 0.7                               # 市价单方向的持续概率
REFILL = 8                              # 队列被打光后重新抽的上限


def uniforms01(seed, n):
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) * 2.0 ** -53


def simulate(n, seed):
    """返回 dict：bid（买一价，tick）、qb、qa（事件之后的队列）、sign（市价单方向，没有为 0）、size（市价单数量）。"""
    u = uniforms01(seed, 6 * n).tolist()
    bid = np.empty(n, dtype=np.int64)
    qb_a = np.empty(n, dtype=np.int64)
    qa_a = np.empty(n, dtype=np.int64)
    sign_a = np.zeros(n, dtype=np.int64)
    size_a = np.zeros(n, dtype=np.int64)
    b, qb, qa, last = 0, 5, 5, 1
    for t in range(n):
        u0, u1, u2, u3, u4, u5 = u[6 * t:6 * t + 6]
        move = 0                                   # +1：卖一被打光，价格上移；−1：买一被打光，价格下移
        if u0 < P_LIMIT:
            k = 1 + int(3 * u3)
            if u1 < 0.5:
                qb += k
            else:
                qa += k
        elif u0 < P_CANCEL:
            k = 1 + int(3 * u3)
            if u1 < 0.5:
                qb -= min(k, qb)
                move = -1 if qb == 0 else 0
            else:
                qa -= min(k, qa)
                move = 1 if qa == 0 else 0
        else:
            s = last if u1 < RHO else (1 if u2 < 0.5 else -1)
            last = s
            k = 1 + int(5 * u3)
            sign_a[t], size_a[t] = s, k
            if s > 0:
                qa -= min(k, qa)
                move = 1 if qa == 0 else 0
            else:
                qb -= min(k, qb)
                move = -1 if qb == 0 else 0
        if move:
            b += move
            qb, qa = 1 + int(REFILL * u4), 1 + int(REFILL * u5)
        bid[t], qb_a[t], qa_a[t] = b, qb, qa
    return {"bid": bid, "qb": qb_a, "qa": qa_a, "sign": sign_a, "size": size_a}


def ofi_events(sim):
    """每个事件的订单流失衡 e_t（Cont 等 2014）：买一价不降时加上新的买一量，不升时减去旧的买一量；卖一反过来。
    价差固定，所以卖一价 = 买一价 + 1。"""
    b, qb, qa = sim["bid"], sim["qb"], sim["qa"]
    pb, pqb, pqa = np.r_[b[0], b[:-1]], np.r_[qb[0], qb[:-1]], np.r_[qa[0], qa[:-1]]
    e = (b >= pb) * qb - (b <= pb) * pqb - (b <= pb) * qa + (b >= pb) * pqa
    return e.astype(float)


def features(sim, k_ofi=20, decay=0.9):
    qb, qa = sim["qb"].astype(float), sim["qa"].astype(float)
    imb = qb / (qb + qa) - 0.5
    flow = np.empty(len(qb))
    z = 0.0
    signed = (sim["sign"] * sim["size"]).astype(float).tolist()
    for t, v in enumerate(signed):
        z = decay * z + v
        flow[t] = z
    e = ofi_events(sim)
    c = np.cumsum(e)
    ofi = c - np.r_[np.zeros(k_ofi), c[:-k_ofi]]
    return {"imbalance": imb, "flow": flow, "ofi": ofi}


def future_move(sim, h):
    """H 个事件之后中间价的变化（tick）；最后 H 个事件没有目标，返回 nan。"""
    b = sim["bid"].astype(float)
    y = np.full(len(b), np.nan)
    y[:-h] = b[h:] - b[:-h]
    return y


def next_move_up(sim):
    """每个事件之后，下一次价格变化是向上（1）还是向下（0）；之后再没有变化的为 −1。"""
    b = sim["bid"]
    out = np.full(len(b), -1)
    nxt = -1
    for t in range(len(b) - 1, -1, -1):
        if t + 1 < len(b) and b[t + 1] != b[t]:
            nxt = 1 if b[t + 1] > b[t] else 0
        out[t] = nxt
    return out


def up_prob_by_imbalance(sim, nbins=10):
    """按 Qb/(Qb+Qa) 分桶，下一次价格变化向上的比例。"""
    r = sim["qb"] / (sim["qb"] + sim["qa"])
    up = next_move_up(sim)
    ok = up >= 0
    edges = np.linspace(0, 1, nbins + 1)
    idx = np.clip(np.digitize(r[ok], edges) - 1, 0, nbins - 1)
    centers, probs, counts = [], [], []
    for i in range(nbins):
        m = idx == i
        if m.sum() > 200:
            centers.append(r[ok][m].mean())
            probs.append(up[ok][m].mean())
            counts.append(int(m.sum()))
    return np.array(centers), np.array(probs), np.array(counts)


def sign_autocorr(sim, max_lag=20):
    s = sim["sign"][sim["sign"] != 0].astype(float)
    s = s - s.mean()
    return np.array([s[:-k] @ s[k:] / (s @ s) for k in range(1, max_lag + 1)])


def evaluate(sim, h=20):
    """前一半训练、后一半检验：每个信号单独和三个合在一起，预测 H 个事件之后的中间价变化。"""
    f = features(sim)
    y = future_move(sim, h)
    n = len(y)
    X = np.column_stack([f["imbalance"], f["flow"], f["ofi"]])
    ok = ~np.isnan(y)
    tr = ok & (np.arange(n) < n // 2)
    te = ok & (np.arange(n) >= n // 2)
    res = {}
    for j, name in enumerate(["imbalance", "flow", "ofi"]):
        A = np.column_stack([np.ones(tr.sum()), X[tr, j]])
        beta = np.linalg.lstsq(A, y[tr], rcond=None)[0]
        pred = beta[0] + beta[1] * X[te, j]
        res[name] = (float(np.corrcoef(pred, y[te])[0, 1]), r2_oos(y[te], pred))
    A = np.column_stack([np.ones(tr.sum()), X[tr]])
    beta = np.linalg.lstsq(A, y[tr], rcond=None)[0]
    pred = beta[0] + X[te] @ beta[1:]
    res["combined"] = (float(np.corrcoef(pred, y[te])[0, 1]), r2_oos(y[te], pred))
    return res, beta, pred, y[te], np.flatnonzero(te)


def r2_oos(y, pred):
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def taker_pnl(pred, y, thresholds, half_spread=0.5):
    """预测的涨幅 > θ 就在卖一买入，< −θ 就在买一卖出，H 个事件后按中间价平仓。每笔平均盈亏（tick）和笔数。"""
    out = []
    for th in thresholds:
        buy, sell = pred > th, pred < -th
        pnl = np.r_[y[buy] - half_spread, -y[sell] - half_spread]
        out.append((th, int(buy.sum() + sell.sum()), float(pnl.mean()) if len(pnl) else float("nan")))
    return out


def latency_pnl(sim, pred, idx, h, th, delays, half_spread=0.5):
    """同样的信号，但晚 d 个事件才成交：在 t+d 时刻的卖一（买一）进场，t+H 时刻按中间价平仓。"""
    b = sim["bid"].astype(float)
    out = []
    for d in delays:
        keep = idx + d < idx + h
        buy, sell = (pred > th) & keep, (pred < -th) & keep
        pnl = np.r_[b[idx[buy] + h] - b[idx[buy] + d] - half_spread, b[idx[sell] + d] - b[idx[sell] + h] - half_spread]
        out.append((d, float(pnl.mean())))
    return out


def kyle_lambda(sim, window=100):
    """每 window 个事件一段：中间价变化对带方向的成交量回归的斜率（每成交 1 单位推动多少 tick）。"""
    n = len(sim["bid"]) // window * window
    dp = sim["bid"][window - 1:n:window].astype(float) - np.r_[0, sim["bid"][window - 1:n - window:window]]
    v = (sim["sign"][:n] * sim["size"][:n]).reshape(-1, window).sum(1).astype(float)
    return float(np.cov(dp, v)[0, 1] / np.var(v, ddof=1))


def ofi_vs_volume(sim, window=50):
    """同一段时间里：中间价的变化对 OFI 之和回归、对带方向的成交量回归，各自的斜率和 R²（Cont 等 2014 的对比）。"""
    n = len(sim["bid"]) // window * window
    b = sim["bid"][:n].astype(float)
    start = np.r_[b[0], b[window - 1:n - window:window]]       # 每段开始前的买一价
    dp = b[window - 1::window] - start
    e = ofi_events(sim)[:n].reshape(-1, window).sum(1)
    v = (sim["sign"][:n] * sim["size"][:n]).reshape(-1, window).sum(1).astype(float)
    out = {}
    for name, x in (("ofi", e), ("volume", v)):
        c = np.cov(x, dp)
        out[name] = (float(c[0, 1] / c[0, 0]), float(c[0, 1] ** 2 / (c[0, 0] * c[1, 1])))
    return out


def tick_rule(sim):
    """推断成交方向：成交价比上一笔成交价高算买，低算卖，一样就沿用上一笔的判断。
    模拟器里买单成交在卖一（事件前的买一价 + 1），卖单成交在买一。返回 (准确率, 成交笔数, 平价成交的比例)。"""
    prev_bid = np.r_[sim["bid"][0], sim["bid"][:-1]]
    t = np.nonzero(sim["sign"])[0]
    s = sim["sign"][t]
    px = prev_bid[t] + (s > 0)
    guess = np.empty(len(t), dtype=np.int64)
    last_guess, last_px = 1, None
    zero = 0
    for j, p in enumerate(px):
        if last_px is not None and p > last_px:
            last_guess = 1
        elif last_px is not None and p < last_px:
            last_guess = -1
        else:
            zero += last_px is not None
        guess[j] = last_guess
        last_px = p
    return float(np.mean(guess == s)), len(t), zero / max(len(t) - 1, 1)


# 博客里的三个例子（价格单位：美元）
def book_pressure(bid, bid_sz, ask, ask_sz):
    return (ask * bid_sz + bid * ask_sz) / (bid_sz + ask_sz)


def trade_impulse(side, qty, avg_size, spread):
    return side * spread * qty / avg_size


if __name__ == "__main__":
    sim = simulate(200_000, 7)
    print("价格移动次数:", int(np.sum(np.diff(sim["bid"]) != 0)), " 最后买一:", sim["bid"][-1])
    c, p, k = up_prob_by_imbalance(sim)
    print("P(下一步向上 | 失衡):", np.round(np.c_[c, p], 3).tolist())
    res, beta, pred, y, idx = evaluate(sim)
    print(res)
    print(taker_pnl(pred, y, [0.0, 0.25, 0.5, 1.0]))
    print(latency_pnl(sim, pred, idx, 20, 0.5, [0, 1, 2, 5, 10]))
    print("交易方向自相关:", sign_autocorr(sim, 5).round(3), " Kyle λ:", kyle_lambda(sim))
    print(book_pressure(98.75, 10, 99.00, 5), book_pressure(98.75, 1, 99.00, 5) + trade_impulse(-1, 9, 15, 0.25))
