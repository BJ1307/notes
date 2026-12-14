"""硬币选择游戏：1 枚公平硬币 + 9 枚未知硬币，100 次抛掷，每次正面得 1。

未知硬币的正面概率来自“以 50% 为中心、近似正态”的分布。本页用 Beta(α, α) 近似：方差 1/(4(2α + 1)) = σ²，
所以 α = (1/(4σ²) − 1)/2。σ 要问面试官；本页默认 σ = 0.15（α ≈ 5.06），并比较 0.05 到“均匀”（σ ≈ 0.29）。

策略的动态规划（近似最优，给出一个下界）：
  状态 = (还剩 n 次, 当前硬币的正面 h、反面 t, 还剩 k 枚没试过的硬币)。
  每一步三选一：继续翻当前硬币；换一枚新硬币（当前这枚以后不再用）；剩下的全用公平硬币（每次 0.5）。
  “换掉的硬币以后再回来用”没有放进状态，所以这是最优值的一个下界（实际差别很小，见测试里的模拟）。
"""
import numpy as np

N, K = 100, 9


def alpha_for_sigma(sigma):
    return (1 / (4 * sigma ** 2) - 1) / 2


def post_mean(alpha, h, t):
    return (alpha + h) / (2 * alpha + h + t)


def solve(alpha, n_total=N, k_total=K, keep_policy=False):
    """返回 W[k][n]（还剩 n 次、k 枚新硬币、手上没有硬币时的最优期望）以及（可选）每个状态的决定。
    决定：0 = 继续，1 = 换新硬币，2 = 剩下全用公平硬币。"""
    W = np.zeros((k_total + 1, n_total + 1))
    W[0] = 0.5 * np.arange(n_total + 1)
    H = np.arange(n_total + 1)
    hh, tt = np.meshgrid(H, H, indexing="ij")
    phat = (alpha + hh) / (2 * alpha + hh + tt)
    pol = {} if keep_policy else None
    for k in range(k_total):                      # 当前手上一枚硬币，另外还剩 k 枚新硬币
        U_prev = np.zeros((n_total + 2, n_total + 2))
        dec_k = np.zeros((n_total + 1, n_total + 1, n_total + 1), np.int8) if keep_policy else None
        for n in range(1, n_total + 1):
            cont = phat * (1 + U_prev[1:n_total + 2, :n_total + 1]) + (1 - phat) * U_prev[:n_total + 1, 1:n_total + 2]
            fair = 0.5 * n
            sw = W[k][n] if k >= 1 else -np.inf
            U = np.maximum(cont, max(fair, sw))
            if keep_policy:
                d = np.where(cont >= max(fair, sw) - 1e-12, 0, np.where(sw >= fair, 1, 2))
                dec_k[n] = d
            U_prev = np.zeros((n_total + 2, n_total + 2))
            U_prev[:n_total + 1, :n_total + 1] = U
            W[k + 1][n] = U[0, 0]                 # 还剩 k + 1 枚新硬币、手上没有：拿一枚新的
        if keep_policy:
            pol[k] = dec_k
    return W, pol


def game_value(sigma, n_total=N, k_total=K):
    return float(solve(alpha_for_sigma(sigma), n_total, k_total)[0][k_total][n_total])


def thresholds(alpha, pol, k, n, m_max=40):
    """还剩 n 次、另外还有 k 枚新硬币时：当前硬币翻了 m 次，至少要几次正面才继续。返回 [(m, 最少正面, 对应的后验均值)]。"""
    out = []
    d = pol[k][n]
    for m in range(1, m_max + 1):
        ok = [h for h in range(m + 1) if d[h, m - h] == 0]
        if ok:
            h = min(ok)
            out.append((m, h, post_mean(alpha, h, m - h)))
    return out


def simulate(alpha, sigma, games=20000, seed=1, truth="normal"):
    """按动态规划的策略玩。真实概率按截断正态（truth='normal'）或 Beta(α, α) 生成。
    返回每局的正面数、每局试过几枚硬币、每局最后在用的硬币的真实概率。"""
    W, pol = solve(alpha, keep_policy=True)
    rng = np.random.default_rng(seed)
    heads = np.zeros(games); tried = np.zeros(games, int)
    for g in range(games):
        if truth == "normal":
            p = rng.normal(0.5, sigma, K)
            while ((p < 0) | (p > 1)).any():
                bad = (p < 0) | (p > 1)
                p[bad] = rng.normal(0.5, sigma, bad.sum())
        else:
            p = rng.beta(alpha, alpha, K)
        k_left, cur, h, t, fair, tot = K - 1, 0, 0, 0, False, 0
        tried[g] = 1
        for n in range(N, 0, -1):
            if fair:
                tot += rng.random() < 0.5
                continue
            d = pol[k_left][n][h, t]
            if d == 1:
                cur += 1; k_left -= 1; h = t = 0; tried[g] += 1
            elif d == 2:
                fair = True
                tot += rng.random() < 0.5
                continue
            x = rng.random() < p[cur]
            tot += x; h += x; t += 1 - x
        heads[g] = tot
    return heads, tried


# ---------- 做市 ----------
def market_ev(alpha, h, t, half, informed, can_decline=True, grid=4001):
    """为真实概率报价：中心放后验均值，半宽 half。
    面试官不看真实概率（informed=False）：你每笔平均赚 half（他和你信息一样，随便选方向都一样）。
    面试官看了真实概率：p 在报价外面他才有利可图；可以不交易时你平均亏 E[(|p − c| − half)⁺]；
    必须交易时你平均赚 half − E|p − c|。"""
    a, b = alpha + h, alpha + t
    c = a / (a + b)
    if not informed:
        return c, half
    x = np.linspace(0, 1, grid)
    from math import lgamma
    logpdf = (a - 1) * np.log(np.clip(x, 1e-300, 1)) + (b - 1) * np.log(np.clip(1 - x, 1e-300, 1)) - (lgamma(a) + lgamma(b) - lgamma(a + b))
    w = np.exp(logpdf); w /= w.sum()
    dev = np.abs(x - c)
    if can_decline:
        return c, -float(w @ np.maximum(dev - half, 0))
    return c, float(half - w @ dev)


def post_sd(alpha, h, t):
    a, b = alpha + h, alpha + t
    return float(np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1))))


def two_arm(aA, bA, aB, bB, n):
    """只有两枚硬币 A、B（Beta 后验参数）、还剩 n 次时的最优期望，以及第一步该翻哪枚（'A' 或 'B'）。"""
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def V(hA, tA, hB, tB, m):
        if m == 0:
            return 0.0
        pA = (aA + hA) / (aA + bA + hA + tA)
        pB = (aB + hB) / (aB + bB + hB + tB)
        vA = pA * (1 + V(hA + 1, tA, hB, tB, m - 1)) + (1 - pA) * V(hA, tA + 1, hB, tB, m - 1)
        vB = pB * (1 + V(hA, tA, hB + 1, tB, m - 1)) + (1 - pB) * V(hA, tA, hB, tB + 1, m - 1)
        return max(vA, vB)

    m = n
    pA = aA / (aA + bA); pB = aB / (aB + bB)
    vA = pA * (1 + V(1, 0, 0, 0, m - 1)) + (1 - pA) * V(0, 1, 0, 0, m - 1)
    vB = pB * (1 + V(0, 0, 1, 0, m - 1)) + (1 - pB) * V(0, 0, 0, 1, m - 1)
    return max(vA, vB), ("A" if vA > vB + 1e-12 else "B"), vA, vB


def keep_vs_switch(alpha, k, n, h, t):
    """手上这枚翻了 h 正 t 反、还剩 n 次、另外 k 枚新硬币：继续的价值和换新的价值（都按之后最优）。"""
    W, _ = solve(alpha)
    # 继续 = 这一次翻当前硬币，之后最优；用一个只多一步的小递推
    a = alpha
    p = post_mean(a, h, t)
    Wk = W[k]

    def U(hh, tt, m):                              # 之后的最优：用 solve 的同一套规则（这里直接重算一个小表）
        return _U_table(alpha, k)[m][hh, tt]
    cont = p * (1 + U(h + 1, t, n - 1)) + (1 - p) * U(h, t + 1, n - 1)
    return cont, (Wk[n] if k >= 1 else -np.inf), 0.5 * n


_cacheU = {}


def _U_table(alpha, k, n_total=N):
    """U[m][h, t]：手上一枚硬币、另外 k 枚新硬币、还剩 m 次时的最优值（和 solve 同一个递推，存下所有 m）。"""
    key = (round(alpha, 6), k, n_total)
    if key in _cacheU:
        return _cacheU[key]
    W, _ = solve(alpha, n_total)
    H = np.arange(n_total + 1)
    hh, tt = np.meshgrid(H, H, indexing="ij")
    phat = (alpha + hh) / (2 * alpha + hh + tt)
    tabs = [np.zeros((n_total + 2, n_total + 2))]
    for m in range(1, n_total + 1):
        prev = tabs[-1]
        cont = phat * (1 + prev[1:n_total + 2, :n_total + 1]) + (1 - phat) * prev[:n_total + 1, 1:n_total + 2]
        sw = W[k][m] if k >= 1 else -np.inf
        U = np.zeros((n_total + 2, n_total + 2))
        U[:n_total + 1, :n_total + 1] = np.maximum(cont, max(0.5 * m, sw))
        tabs.append(U)
    _cacheU[key] = tabs
    return tabs


def draw_truth(rng, sigma, size):
    p = rng.normal(0.5, sigma, size)
    while ((p < 0) | (p > 1)).any():
        bad = (p < 0) | (p > 1)
        p[bad] = rng.normal(0.5, sigma, bad.sum())
    return p


def explore_commit(m, sigma, games=40000, seed=2, coins=K, n_total=N):
    """先把每枚未知硬币各翻 m 次，再一直用正面最多的那枚（并列取第一枚）。返回平均正面数。"""
    rng = np.random.default_rng(seed)
    P = np.array([draw_truth(rng, sigma, coins) for _ in range(games)])
    obs = rng.binomial(m, P)
    best = P[np.arange(games), obs.argmax(1)]
    rest = n_total - m * coins
    return float((obs.sum(1) + rng.binomial(rest, best)).mean()) if rest >= 0 else float("nan")


def oracle(sigma, games=40000, seed=3, coins=K, n_total=N):
    """事先知道哪枚最好（上限）：100 × E[max(p₁..p₉, 0.5)]。"""
    rng = np.random.default_rng(seed)
    P = np.array([draw_truth(rng, sigma, coins) for _ in range(games)])
    return float(n_total * np.maximum(P.max(1), 0.5).mean())


# ---------- 拓展 ----------

def adverse_normal(sd, half):
    """拓展 2：真实值近似正态（标准差 sd，中心就是你的报价中心），对方看过真实值、可以不交易，
    报价半宽 half 时你每份平均亏 E[(|p − c| − half)^+] = 2·sd·[φ(k) − k(1 − Φ(k))]，k = half / sd。"""
    from scipy.stats import norm
    k = half / sd
    return 2 * sd * (norm.pdf(k) - k * norm.sf(k))


def blom_max(n):
    """拓展 1：n 个独立标准正态里最大值的期望，Blom 近似 Φ⁻¹((n − 0.375)/(n + 0.25))。"""
    from scipy.stats import norm
    return float(norm.ppf((n - 0.375) / (n + 0.25)))
