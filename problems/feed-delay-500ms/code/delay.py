"""第 60 题：行情数据有固定 500ms 延迟，怎么办。

时间网格：每格 10ms，延迟 d = 50 格。四个模拟：
  alpha_retained   信号是 AR(1)（寿命 τ），延迟 d 后还能吃到多少 alpha：理论 φ^d = exp(−d/τ)
  stale_quotes     按 d 格以前的中间价挂买卖单，被拿到实时数据的人挑走时亏多少
  estimate_delay   用一个实时参照（自己的成交回报、或更快的行情）和慢行情做收益率的互相关，找峰值所在的滞后
  nowcast          看不到实时的 A，但能看到实时的、和 A 相关的 B：用 B 这段时间的变动去补 A
随机数用 splitmix64 + Box–Muller，和 C++ 版本逐位相同。
"""
from math import erf, exp, pi, sqrt

import numpy as np

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)
TWO53 = 2.0 ** -53
TICK_MS = 10            # 每格 10 毫秒
DELAY = 50              # 500ms = 50 格


def splitmix64(seed, n):
    """第 i 个随机数 = 把 seed + i·GOLDEN 搅拌三次（uint64 溢出就是对 2^64 取模）。"""
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        return z ^ (z >> np.uint64(31))


def normals(seed, n):
    """n 个标准正态数（Box–Muller）。"""
    o = splitmix64(seed, 2 * n)
    u1 = ((o[0::2] >> np.uint64(11)).astype(np.float64) + 1.0) * TWO53
    u2 = (o[1::2] >> np.uint64(11)).astype(np.float64) * TWO53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def ar1(e, phi):
    """平稳 AR(1)：s₀ = e₀，s_t = φ s_{t−1} + √(1−φ²) e_t，方差一直是 1。"""
    s = np.empty_like(e)
    s[0] = e[0]
    c = sqrt(1.0 - phi * phi)
    for t in range(1, len(e)):
        s[t] = phi * s[t - 1] + c * e[t]
    return s


def alpha_retained(tau_ticks, d, n, seed, a=0.2):
    """信号 s 的寿命 τ 格（φ = e^{−1/τ}），下一格收益 r_{t+1} = a·s_t + 噪声。
    没有延迟时持仓 s_t；有延迟时只能持仓 s_{t−d}。返回 (模拟的 收益比, 理论 φ^d)。"""
    phi = exp(-1.0 / tau_ticks)
    z = normals(seed, 2 * n)
    s = ar1(z[:n], phi)
    r = np.empty(n)
    r[1:] = a * s[:-1] + z[n + 1:]          # r[t] 是 t−1 到 t 的收益
    r[0] = 0.0
    pnl0 = np.sum(s[d:-1] * r[d + 1:])       # 无延迟：t 时刻持仓 s_t，赚 r_{t+1}
    pnld = np.sum(s[:-d - 1] * r[d + 1:])    # 有延迟：t 时刻只知道 s_{t−d}
    return pnld / pnl0, phi ** d


def stale_quotes(n, sigma, half_spread, d, seed):
    """中间价 m 是随机游走（每格标准差 sigma，单位 bp）。我们每格按 m_{t−d} ± h 挂单；
    拿到实时价格的人只要 m_t 越过我们的价就来吃，我们亏 |m_t − m_{t−d}| − h。
    返回 (被挑走的比例, 每格平均亏损)。"""
    m = np.cumsum(sigma * normals(seed, n))
    move = np.abs(m[d:] - m[:-d])             # 我们的报价落后了多少
    loss = np.maximum(move - half_spread, 0.0)
    return float(np.mean(move > half_spread)), float(np.mean(loss))


def phi_pdf(x):
    return exp(-x * x / 2) / sqrt(2 * pi)


def Phi(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def stale_quotes_theory(sigma, half_spread, d):
    """s = σ√d 是落后的价格变动的标准差，c = h/s。
    被挑走的概率 2(1 − Φ(c))；每格平均亏损 E[(|Z|s − h)⁺] = 2s[φ(c) − c(1 − Φ(c))]。"""
    s = sigma * sqrt(d)
    c = half_spread / s
    return 2 * (1 - Phi(c)), 2 * s * (phi_pdf(c) - c * (1 - Phi(c)))


def make_feeds(n, delay, jitter, seed, sigma=1.0, noise=0.2):
    """实时价格 x（随机游走）；慢行情 y_t = x_{t − d_t} + 小噪声。
    d_t = delay + 慢慢漂移的抖动（AR(1)，标准差 jitter 格），而且数据按顺序到达（看到的下标不会倒退）。"""
    x = np.cumsum(sigma * normals(seed, n))
    wander = ar1(normals(seed + 1, n), 0.999) * jitter
    d_t = delay + np.rint(wander).astype(int)
    idx = np.maximum.accumulate(np.clip(np.arange(n) - d_t, 0, n - 1))   # 按顺序到达
    y = x[idx] + noise * normals(seed + 2, n)
    return x, y, d_t


def estimate_delay(fast, slow, max_lag):
    """收益率的互相关：corr(Δfast_{t−k}, Δslow_t)，k = 0..max_lag。峰值所在的 k 就是延迟的估计。"""
    fr, sr = np.diff(fast), np.diff(slow)
    c = np.empty(max_lag + 1)
    for k in range(max_lag + 1):
        a, b = fr[: len(fr) - k], sr[k:]
        c[k] = np.corrcoef(a, b)[0, 1]
    return int(np.argmax(c)), c


def nowcast(n, rho, d, seed):
    """A 和 B 每格收益相关 ρ，标准差都是 1。A 的行情慢 d 格，B 是实时的。
    朴素估计：A_t ≈ A_{t−d}；补全估计：A_t ≈ A_{t−d} + ρ (B_t − B_{t−d})。返回两者误差的方差（理论 d 和 (1−ρ²)d）。"""
    z = normals(seed, 2 * n).reshape(2, n)
    ra = z[0]
    rb = rho * z[0] + sqrt(1 - rho * rho) * z[1]
    A, B = np.cumsum(ra), np.cumsum(rb)
    naive = A[d:] - A[:-d]
    fixed = naive - rho * (B[d:] - B[:-d])
    return float(np.var(naive)), float(np.var(fixed))


if __name__ == "__main__":
    for tau in (10, 100, 1000, 6000):
        print("τ =", tau * TICK_MS / 1000, "秒:", [round(v, 4) for v in alpha_retained(tau, DELAY, 400_000, 1)])
    print("挂单被挑走:", stale_quotes(1_000_000, 0.065, 0.25, DELAY, 2), stale_quotes_theory(0.065, 0.25, DELAY))
    x, y, _ = make_feeds(200_000, DELAY, 0, 3)
    print("估计的延迟:", estimate_delay(x, y, 100)[0])
    print("补全:", nowcast(200_000, 0.8, DELAY, 4))
