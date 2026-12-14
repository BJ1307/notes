"""第 328 题（citsec onsite）：1–100 卡牌群体做市。

8 名玩家，每人从 1–100 里拿 2 张（不放回，共 16 张），每人弃 1 张，合约 = 8 张留下的牌之和。
记 p = 一个玩家弃掉较小那张（留下较大那张）的概率。
"""
import numpy as np

N, PLAYERS = 100, 8


def pair_stats(n=N):
    """两张不同的牌（1..n）：较大、较小的期望，较大那张的标准差，平均数的标准差，差的期望。"""
    a, b = np.triu_indices(n, k=1)
    lo, hi = a + 1.0, b + 1.0
    return dict(E_hi=hi.mean(), E_lo=lo.mean(), sd_hi=hi.std(), sd_avg=((hi + lo) / 2).std(), E_gap=(hi - lo).mean())


def kept_mean(p, n=N):
    """一个不认识的玩家留下的牌的期望：p × E[大] + (1 − p) × E[小] = (n + 1)(1 + p)/3。"""
    return (n + 1) * (1 + p) / 3


def simulate_sum(p, trials=40_000, seed=1):
    """最终 8 张留下的牌之和的模拟分布。"""
    rng = np.random.default_rng(seed)
    out = np.empty(trials)
    for t in range(trials):
        c = (rng.choice(N, 2 * PLAYERS, replace=False) + 1).reshape(PLAYERS, 2)
        keep = np.where(rng.random(PLAYERS) < p, c.max(1), c.min(1))
        out[t] = keep.sum()
    return out


def kept_after_highlow(discarded_lower, n=N):
    """第 3 轮：只知道弃牌比留牌小（True）还是大（False）。"""
    return 2 * (n + 1) / 3 if discarded_lower else (n + 1) / 3


def kept_after_exact(d, discarded_lower, n=N):
    """第 4 轮：知道弃牌恰好是 d。弃的是小的 → 留牌均匀在 d+1..n；弃的是大的 → 留牌均匀在 1..d−1。"""
    return (d + 1 + n) / 2 if discarded_lower else d / 2


def theo_spread_round1(trials=200_000, seed=2):
    """第 1 轮按“每人两张牌的平均”估值时，另一个玩家的估值和你的估值之差的平均绝对值。"""
    rng = np.random.default_rng(seed)
    diffs = np.empty(trials)
    for t in range(trials):
        c = rng.choice(N, 4, replace=False) + 1
        diffs[t] = (c[0] + c[1]) / 2 - (c[2] + c[3]) / 2
    return np.abs(diffs).mean(), diffs.std()


def p_bottom4(d, p=0.8, trials=20_000, seed=3):
    """边池：你弃 d，其余 7 人按 p 的概率弃小牌，你的弃牌在 8 张弃牌里排最低的 4 张之内的概率。"""
    rng = np.random.default_rng(seed)
    pool = np.array([x for x in range(1, N + 1) if x != d])
    hit = 0
    for _ in range(trials):
        c = rng.choice(pool, 14, replace=False).reshape(7, 2)
        dis = np.where(rng.random(7) < p, c.min(1), c.max(1))
        hit += (dis < d).sum() <= 3
    return hit / trials


def discard_choice(hi, lo, position, side_pot_value=0.0, p_low_if_keep_hi=0.0, p_low_if_keep_lo=0.0):
    """弃哪张：比较“合约盈亏 + 边池期望”。position > 0 是多头（每多 1 点赚 position）。
    留大牌：合约多 position × (hi − lo)；弃小牌还能拿边池（概率 p_low_if_keep_hi）。"""
    keep_hi = position * (hi - lo) + side_pot_value * p_low_if_keep_hi
    keep_lo = side_pot_value * p_low_if_keep_lo
    return "弃小留大" if keep_hi >= keep_lo else "弃大留小"
