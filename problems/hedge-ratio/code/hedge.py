"""第 93 题：用回归斜率当对冲比例会出什么问题；A 对 B 和 B 对 A 两个斜率的乘积；怎么做成对称的。

  normals(seed, n)               splitmix64 + Box–Muller（向量化，和 C++ 一致）
  factor_pair(n, seed, ...)      两只股票的日收益：a = βa·f + σa·εa，b = βb·f + σb·εb
  moments(a, b)                  方差、协方差、相关系数
  ratios(a, b)                   各种“A 对 B”的对冲比例：OLS(A|B)、1/OLS(B|A)、几何平均（RMA）、TLS、Deming
  hedged_var(a, b, h)            持有 1 份 A、卖出 h 份 B 的组合方差
  swap_check(a, b)               交换 A、B 以后，各估计量是不是互为倒数
  attenuation(n, seed, noise)    B 的观测带噪声（报价不同步、买卖价跳动）时，OLS 斜率被压小
  epps(...)                      不同步交易：采样间隔越短，测到的相关和 β 越小（Epps 效应）
  spurious(reps, n, seed)        用价格水平而不是收益回归：两条独立的随机游走也“显著”
  rolling(n, seed, windows)      β 随时间变化时，滚动窗口的长度怎么选：样本外的对冲后方差
"""
import numpy as np

GOLDEN = np.uint64(0x9E3779B97F4A7C15)


def splitmix64(seed, n):
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def normals(seed, n):
    o = splitmix64(seed, 2 * n)
    u1 = ((o[0::2] >> np.uint64(11)).astype(np.float64) + 1.0) * 2.0 ** -53
    u2 = (o[1::2] >> np.uint64(11)).astype(np.float64) * 2.0 ** -53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def factor_pair(n=500, seed=1, beta_a=1.0, beta_b=0.8, sig_a=1.0, sig_b=0.5):
    z = normals(seed, 3 * n)
    f = z[:n]
    return beta_a * f + sig_a * z[n:2 * n], beta_b * f + sig_b * z[2 * n:]


def moments(a, b):
    a, b = a - a.mean(), b - b.mean()
    saa, sbb, sab = a @ a / len(a), b @ b / len(b), a @ b / len(a)
    return saa, sbb, sab, sab / np.sqrt(saa * sbb)


def deming(saa, sbb, sab, delta):
    """A 对 B 的 Deming 斜率；delta = A 的误差方差 / B 的误差方差。delta → ∞ 是 OLS(A|B)。"""
    d = saa - delta * sbb
    return (d + np.sqrt(d * d + 4 * delta * sab * sab)) / (2 * sab)


def ratios(a, b, delta=1.0):
    saa, sbb, sab, rho = moments(a, b)
    ols_ab, ols_ba = sab / sbb, sab / saa
    return {
        "OLS(A|B)": ols_ab,
        "1/OLS(B|A)": 1 / ols_ba,
        "RMA（几何平均）": np.sign(rho) * np.sqrt(saa / sbb),
        "TLS（垂直距离）": deming(saa, sbb, sab, 1.0),
        "Deming": deming(saa, sbb, sab, delta),
        "_rho": rho, "_product": ols_ab * ols_ba,
    }


def hedged_var(a, b, h):
    r = a - h * b
    return float(np.var(r))


def swap_check(a, b):
    ab, ba = ratios(a, b), ratios(b, a)
    out = []
    for k in ("OLS(A|B)", "RMA（几何平均）", "TLS（垂直距离）"):
        out.append((k, ab[k], ba[k], ab[k] * ba[k]))
    return out


def attenuation(n=5000, seed=3, noise=(0.0, 0.25, 0.5, 1.0)):
    """真实收益 a = 1.2·b + e。我们看到的是 b_obs = b + u（u 是测量噪声）。"""
    z = normals(seed, 3 * n)
    b = z[:n]
    a = 1.2 * b + 0.5 * z[n:2 * n]
    rows = []
    for s in noise:
        b_obs = b + s * z[2 * n:]
        saa, sbb, sab, rho = moments(a, b_obs)
        h = sab / sbb
        rows.append((s, h, 1.2 / (1 + s * s), hedged_var(a, b, h), hedged_var(a, b, 1.2)))
    return rows


def epps(days=20, secs=23400, rate_a=0.5, rate_b=1 / 30, rho=0.6, vol=1e-4, seed=5, dts=(1, 5, 15, 60, 300, 900, 1800)):
    """两只股票的“真实价格”每秒按相关系数 rho 随机游走；A 平均每 2 秒成交一次，B 平均每 30 秒一次，
    我们只看得到最近一笔成交的价格。按间隔 dt 采样，算收益的相关系数和 A 对 B 的 β（真实 β = rho，因为两者波动率相同）。"""
    rng = np.random.default_rng(seed)
    T = days * secs
    z1, z2 = rng.standard_normal(T), rng.standard_normal(T)
    pa = np.cumsum(vol * z1)
    pb = np.cumsum(vol * (rho * z1 + np.sqrt(1 - rho * rho) * z2))
    idx = np.arange(T)
    last_a = np.maximum.accumulate(np.where(rng.random(T) < rate_a, idx, 0))   # 到每一秒为止最近一次成交在哪一秒
    last_b = np.maximum.accumulate(np.where(rng.random(T) < rate_b, idx, 0))
    oa, ob = pa[last_a], pb[last_b]                                            # 看到的价格 = 最近一次成交的价格
    rows = []
    for dt in dts:
        g = np.arange(0, T, dt)
        ra, rb = np.diff(oa[g]), np.diff(ob[g])
        keep = (g[1:] % secs) >= dt                                            # 去掉跨日的那一段
        ra, rb = ra[keep], rb[keep]
        c = np.corrcoef(ra, rb)[0, 1]
        rows.append((dt, c, np.cov(ra, rb)[0, 1] / np.var(rb, ddof=1)))
    return rows


def spurious(reps=2000, n=250, seed=7):
    """两条独立的随机游走（价格水平），用 OLS 回归：|t| > 2 的比例、R² 的中位数；用收益（差分）再做一遍。"""
    rng = np.random.default_rng(seed)
    out = {"levels": [], "returns": []}
    for _ in range(reps):
        ea, eb = rng.standard_normal(n), rng.standard_normal(n)
        for key, (y, x) in (("levels", (np.cumsum(ea), np.cumsum(eb))), ("returns", (ea, eb))):
            xc, yc = x - x.mean(), y - y.mean()
            b = xc @ yc / (xc @ xc)
            r = yc - b * xc
            se = np.sqrt(r @ r / (n - 2) / (xc @ xc))
            out[key].append((abs(b / se) > 2, 1 - (r @ r) / (yc @ yc)))
    return {k: (np.mean([v[0] for v in vs]), np.median([v[1] for v in vs])) for k, vs in out.items()}


def beta_path(n, seed):
    """真实的 β 随时间慢慢漂移（随机游走），第 n/2 天还有一次跳变。"""
    z = normals(seed, 4 * n)
    beta = 1.0 + np.cumsum(0.01 * z[:n])
    beta[n // 2:] += 0.4
    b = z[n:2 * n]
    a = beta * b + 0.6 * z[2 * n:3 * n]
    return a, b, beta


def rolling(n=3000, seed=11, windows=(20, 60, 120, 250, 500, 1000)):
    """每天用过去 W 天估计 OLS(A|B)，第二天按它对冲。返回各窗口长度的样本外对冲后方差，以及“知道真实 β”时的方差。"""
    a, b, beta = beta_path(n, seed)
    start = max(windows)
    res = {}
    for W in windows:
        h = np.empty(n - start)
        for t in range(start, n):
            aw, bw = a[t - W:t], b[t - W:t]
            bc = bw - bw.mean()
            h[t - start] = bc @ (aw - aw.mean()) / (bc @ bc)
        res[W] = float(np.mean((a[start:] - h * b[start:]) ** 2))
    res["真实 β"] = float(np.mean((a[start:] - beta[start:] * b[start:]) ** 2))
    res["全样本一个 β（用了未来）"] = float(np.mean((a[start:] - (moments(a, b)[2] / moments(a, b)[1]) * b[start:]) ** 2))
    return res


if __name__ == "__main__":
    a, b = factor_pair()
    r = ratios(a, b)
    print({k: round(float(v), 4) for k, v in r.items()})
    print([(k, round(hedged_var(a, b, r[k]), 4)) for k in ("OLS(A|B)", "1/OLS(B|A)", "RMA（几何平均）", "TLS（垂直距离）")])
    print(swap_check(a, b))
    print(attenuation())
    for row in epps():
        print([round(float(v), 4) for v in row])
    print(spurious(500))
    print(rolling())
