"""第 330 题（citsec onsite）：1–100 卡牌群体做市的核对和画图代码。

模型：
- 8 名玩家，从 1..100 里不放回各拿 2 张。一个人的两张牌记为 L < H。
- x = 一个陌生玩家留牌的期望（市场中心 = 8x）。
- 弃牌规则：买入的人（多头）留 H；卖出的人（空头）留 L，但如果两张牌差得不大（H − L ≤ T），
  他宁可弃小牌去争边池，留 H。T = 0 表示没有边池（卖出的人一律留 L）。
- 交易规则：每个人按"成交以后自己会留下的那张牌"估值。
  差 > T 的人：买就留 H、卖就留 L，买入当且仅当 H − x > x − L，也就是平均数 (L + H)/2 > x；
  差 ≤ T 的人：不管买卖都留 H，买入当且仅当 H > x。
  正好相等的情形两边各算一半。没有边池时，这就是面经说的"按自己两张牌的平均数估值"。
"""
import numpy as np

N, PLAYERS = 100, 8
_lo, _hi = np.triu_indices(N, k=1)
L_ALL, H_ALL = _lo + 1.0, _hi + 1.0          # 全部 4950 种两张牌的组合，等可能


def pair_stats():
    """较大、较小的期望，较大那张的标准差，两张平均数的标准差，两张之差的期望。"""
    L, H = L_ALL, H_ALL
    return dict(E_hi=H.mean(), E_lo=L.mean(), sd_hi=H.std(), sd_avg=((H + L) / 2).std(), E_gap=(H - L).mean())


def buy_weight(L, H, x, T=0):
    """买入的权重：1 买、0 卖、0.5 两边无差别。"""
    small = (H - L) <= T
    score = np.where(small, H - x, (L + H) / 2 - x)
    return np.where(score > 0, 1.0, np.where(score < 0, 0.0, 0.5))


def kept_if_sell(L, H, T=0):
    """卖出的人留哪张。"""
    return np.where(H - L > T, L, H)


def cond_means(x, T=0):
    """按交易方向分组的留牌期望（对 4950 种组合平均）。"""
    wb = buy_weight(L_ALL, H_ALL, x, T)
    ws = 1 - wb
    ks = kept_if_sell(L_ALL, H_ALL, T)
    e_buy = (wb * H_ALL).sum() / wb.sum()
    e_sell = (ws * ks).sum() / ws.sum()
    p_buy = wb.mean()
    p_keep_hi = (wb + ws * (ks == H_ALL)).mean()
    return dict(p_buy=p_buy, e_buy=e_buy, e_sell=e_sell, e_all=p_buy * e_buy + (1 - p_buy) * e_sell, p_keep_hi=p_keep_hi)


def fair_x(T=0, iters=300):
    """不动点：x 是一个陌生玩家留牌的期望，而每个人又以 x 为分界决定买卖。"""
    x = 50.5
    for _ in range(iters):
        x = cond_means(x, T)["e_all"]
    return x


def naive_center(p):
    """把"弃小留大的比例 p"当成和牌无关时的中心：8 × (p E[H] + (1 − p) E[L])。"""
    return PLAYERS * (p * H_ALL.mean() + (1 - p) * L_ALL.mean())


def edge_per_player(x, T=0):
    """一个对手在中间价上和你成交，他留下的牌比 x 平均好多少（买的人看 K − x，卖的人看 x − K）。"""
    wb = buy_weight(L_ALL, H_ALL, x, T)
    ks = kept_if_sell(L_ALL, H_ALL, T)
    return (wb * (H_ALL - x) + (1 - wb) * (x - ks)).mean()


def naive_theo_gap(trials=400_000, seed=2):
    """只看"两个人两张牌的平均数之差"：平均绝对差和标准差。"""
    rng = np.random.default_rng(seed)
    c = np.argsort(rng.random((trials, N)), axis=1)[:, :4] + 1.0
    d = (c[:, 0] + c[:, 1]) / 2 - (c[:, 2] + c[:, 3]) / 2
    return np.abs(d).mean(), d.std()


def deal(rng, trials):
    """trials 局，每局 16 张不同的牌，形状 (trials, 8, 2)，每人 [小, 大]。"""
    c = np.argsort(rng.random((trials, N)), axis=1)[:, :2 * PLAYERS] + 1.0
    return np.sort(c.reshape(trials, PLAYERS, 2), axis=2)


def play(cards, x, T=0, mm_opt=True, rng=None):
    """按模型走一遍。玩家 0 是做市的你，其余 7 人和你成交。
    返回 side（+1 买、−1 卖，你自己记 0）、kept（每人留下的牌）、S（8 张之和）。
    mm_opt=True：你按自己的净头寸弃牌（净空留小，否则留大）；False：你随便留一张。"""
    rng = rng or np.random.default_rng(0)
    lo, hi = cards[..., 0], cards[..., 1]
    wb = buy_weight(lo, hi, x, T)
    side = np.where(rng.random(wb.shape) < wb, 1, -1)
    side[..., 0] = 0
    kept = np.where(side == -1, kept_if_sell(lo, hi, T), hi)
    net = -side[..., 1:].sum(-1)
    if mm_opt:
        mine = np.where(net < 0, lo[..., 0], hi[..., 0])
    else:
        mine = np.where(rng.random(net.shape) < 0.5, hi[..., 0], lo[..., 0])
    kept[..., 0] = mine
    return side, kept, kept.sum(-1)


def mm_pnl(trials=200_000, T=0, w=0.0, mm_opt=True, seed=5):
    """你以 8x 为中心、宽度 w 做市，7 人强制成交（各 1 手）。返回平均每个对手给你的盈亏、S 的均值和标准差。"""
    rng = np.random.default_rng(seed)
    x = fair_x(T)
    m = PLAYERS * x
    cards = deal(rng, trials)
    side, kept, S = play(cards, x, T, mm_opt, rng)
    pnl = (side[:, 1:] * (m - S[:, None]) + w / 2).sum(-1)
    return pnl.mean() / (PLAYERS - 1), S.mean(), S.std()


def breakeven_width(trials=200_000, T=0, mm_opt=True, seed=5):
    """让你的期望盈亏为 0 的宽度。"""
    return -2 * mm_pnl(trials, T, 0.0, mm_opt, seed)[0]


def simulate_sum(T=0, trials=100_000, seed=11):
    """按模型（你也照常按自己的头寸弃牌）模拟 8 张留牌之和。"""
    rng = np.random.default_rng(seed)
    x = fair_x(T)
    return play(deal(rng, trials), x, T, True, rng)[2]


def p_bottom4(d, x, T, trials=40_000, seed=3):
    """边池：你弃 d，其余 7 人按模型交易、弃牌，你的弃牌排在 8 张弃牌最低 4 张之内的概率。"""
    rng = np.random.default_rng(seed)
    pool = np.array([v for v in range(1, N + 1) if v != d], dtype=float)
    idx = np.argsort(rng.random((trials, len(pool))), axis=1)[:, :14]
    c = np.sort(pool[idx].reshape(trials, 7, 2), axis=2)
    lo, hi = c[..., 0], c[..., 1]
    buy = rng.random(lo.shape) < buy_weight(lo, hi, x, T)
    kept = np.where(buy, hi, kept_if_sell(lo, hi, T))
    disc = np.where(kept == hi, lo, hi)
    return ((disc < d).sum(-1) <= 3).mean()


def reveal_set(bought, discarded_lower, d=None, x=50.5, T=0):
    """和公开信息一致的所有组合，返回它们留下的牌和权重。
    bought：第 1 轮买（True）还是卖；discarded_lower：第 3 轮公布弃小（留大）还是弃大（None 表示还不知道）；
    d：第 4 轮公布的弃牌（None 表示还不知道）。"""
    wb = buy_weight(L_ALL, H_ALL, x, T)
    w = wb if bought else 1 - wb
    kept = H_ALL if bought else kept_if_sell(L_ALL, H_ALL, T)
    keep_hi = kept == H_ALL
    if discarded_lower is not None:
        w = w * (keep_hi if discarded_lower else ~keep_hi)
    if d is not None:
        disc = np.where(keep_hi, L_ALL, H_ALL)
        w = w * (disc == d)
    return kept, w


def reveal_stats(bought, discarded_lower=None, d=None, x=50.5, T=0):
    """公开信息给定以后，留牌的期望、标准差、最小值、最大值、可能的组合数；没有一致的组合时返回 None。"""
    kept, w = reveal_set(bought, discarded_lower, d, x, T)
    if w.sum() == 0:
        return None
    m = (w * kept).sum() / w.sum()
    sd = np.sqrt((w * (kept - m) ** 2).sum() / w.sum())
    on = w > 0
    return dict(mean=m, sd=sd, lo=kept[on].min(), hi=kept[on].max(), n=int(on.sum()))


def example_game(seed=7, T=0):
    """一局完整的例子：每个人的牌、交易方向、留牌，以及每一轮你对每个人留牌的估计和第 4 轮的标准差。"""
    rng = np.random.default_rng(seed)
    x = fair_x(T)
    cards = deal(rng, 1)
    side, kept, S = play(cards, x, T, True, rng)
    rows = []
    for i in range(PLAYERS):
        lo, hi = cards[0, i]
        k = kept[0, i]
        dl = bool(k == hi)
        disc = lo if dl else hi
        if i == 0:
            est, sd4 = [k, k, k, k], 0.0
        else:
            b = bool(side[0, i] == 1)
            r4 = reveal_stats(b, dl, int(disc), x, T)
            est = [x, reveal_stats(b, None, None, x, T)["mean"], reveal_stats(b, dl, None, x, T)["mean"], r4["mean"]]
            sd4 = r4["sd"]
        rows.append(dict(i=i, lo=lo, hi=hi, side=int(side[0, i]), kept=k, disc=disc, dl=dl, est=est, sd4=sd4))
    return rows, float(S[0]), x


def round_info(x=50.5, T=0):
    """每一轮公开信息下，一个陌生对手留牌的平均绝对偏差和平均条件方差。
    第 2 轮知道买卖方向；第 3 轮再加弃小还是弃大；第 4 轮再加弃牌的数字。
    返回 {轮次: (E|K − E[K|信息]|, E[Var(K|信息)])}。"""
    import pandas as pd
    wb = buy_weight(L_ALL, H_ALL, x, T)
    ks = kept_if_sell(L_ALL, H_ALL, T)
    df = pd.concat([
        pd.DataFrame(dict(w=wb, side=1, kept=H_ALL, disc=L_ALL)),
        pd.DataFrame(dict(w=1 - wb, side=-1, kept=ks, disc=np.where(ks == H_ALL, L_ALL, H_ALL))),
    ])
    df = df[df.w > 0]
    df["hi"] = df.kept > df.disc
    out = {}
    for r, keys in ((2, ["side"]), (3, ["side", "hi"]), (4, ["side", "hi", "disc"])):
        g = df.groupby(keys)
        m = g.apply(lambda t: np.average(t.kept, weights=t.w), include_groups=False).rename("m")
        t = df.join(m, on=keys)
        dev = (t.kept - t.m).abs()
        out[r] = (np.average(dev, weights=t.w), np.average(dev ** 2, weights=t.w))
    return out


def round4_interval(d, bought):
    """没有边池时，第 4 轮的留牌区间（不算两张之和正好 101 的无差别情形）。
    买入的人弃的是小牌 d：留下的 h 满足 h > d 且 d + h > 101；卖出的人弃的是大牌 d：留下的 l 满足 l < d 且 l + d < 101。"""
    if bought:
        lo, hi = max(d + 1, 102 - d), N
    else:
        lo, hi = 1, min(d - 1, 100 - d)
    return (lo, hi) if lo <= hi else None


def round4_brute(d, bought):
    """同上，用全部组合暴力枚举（核对用）。"""
    s = L_ALL + H_ALL
    if bought:
        m = (s > 101) & (L_ALL == d)
        v = H_ALL[m]
    else:
        m = (s < 101) & (H_ALL == d)
        v = L_ALL[m]
    return v
