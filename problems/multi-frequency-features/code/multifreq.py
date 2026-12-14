"""第 85 题：更新频率、预测周期差很多的特征怎么一起用（一个每秒更新、一个每天更新一次）。

模拟市场（单位：1 "秒"；一天 T 秒，共 D 天）：
  慢特征 S_d  ~ N(0,1)，每天开盘前公布一次，整天不变；它让当天每秒多出 KAPPA_S·S_d / T 的漂移
  当天还有一个看不见的共同冲击 U_d ~ N(0,1)，每秒多出 KAPPA_U·U_d / T
  快特征 F_t  每秒更新的 AR(1)：F_t = PHI·F_{t−1} + √(1−PHI²)·e_t，它让下一秒的收益多出 BETA_F·F_t
  每秒收益  r_t = (KAPPA_S·S_d + KAPPA_U·U_d)/T + BETA_F·F_{t−1} + ε_t，ε_t ~ N(0,1)

  simulate()            生成 S、U、F、r
  forward_return(r, h)  每个时刻 t 往后 h 秒的累计收益（只保留不跨天的）
  ic_curve(...)         两个特征在不同预测周期 h 上的信息系数（相关系数）
  fit_components(...)   各自在"自己的频率"上估计：快特征用逐秒数据，慢特征用日数据
  term_structure(...)   把两个分量按周期 h 叠加成一个预测：β_f·F·(1−φ^h)/(1−φ) + κ_s·S·h/T
  compare_at_horizon()  在 h 秒的决策周期上比较几种组合方式的样本外 R²
  timing_markout()      慢信号定"今天要买"，快信号定"什么时候买"：比较成交后的价格走势
随机数用 splitmix64 + Box–Muller，和 C++ 版本相同。
"""
import numpy as np

T = 2000            # 一天多少秒（缩短了的交易日）
D = 250             # 多少天
KAPPA_S = 4.5       # 慢特征每天带来的期望收益（单位：每秒噪声的标准差）
KAPPA_U = 15.0      # 每天看不见的共同冲击
BETA_F = 0.05       # 快特征对下一秒收益的系数
PHI = 0.9           # 快特征的持续性：大约 10 秒就忘掉

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)


def normals(seed, n):
    """splitmix64 产生 2n 个 64 位整数，Box–Muller 变成 n 个标准正态数。"""
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, 2 * n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        z = z ^ (z >> np.uint64(31))
    u1 = ((z[0::2] >> np.uint64(11)).astype(np.float64) + 1.0) * 2.0 ** -53
    u2 = (z[1::2] >> np.uint64(11)).astype(np.float64) * 2.0 ** -53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def simulate(seed=1, days=D, t_day=T, kappa_s=KAPPA_S, kappa_u=KAPPA_U, beta_f=BETA_F, phi=PHI):
    n = days * t_day
    z = normals(seed, 2 * days + 2 * n)
    S, U = z[:days], z[days:2 * days]                      # 每天一个
    e, eps = z[2 * days:2 * days + n], z[2 * days + n:]    # 每秒一个
    from scipy.signal import lfilter
    a = np.sqrt(1 - phi * phi)
    # AR(1)：F[t] = φ·F[t−1] + a·e[t]。lfilter 就是这个递推（C 写的，比 Python 循环快几十倍）；
    # 初值 zi 让 F[0] = e[0]（从平稳分布开始）
    F = lfilter([a], [1.0, -phi], e, zi=[e[0] * (1 - a)])[0]
    day = np.repeat(np.arange(days), t_day)                # 每一秒属于第几天
    drift = (kappa_s * S + kappa_u * U)[day] / t_day       # 每秒的日内漂移
    r = drift + eps
    r[1:] += beta_f * F[:-1]                               # 上一秒的快特征影响这一秒
    return {"S": S, "U": U, "F": F, "r": r, "day": day, "T": t_day, "D": days}


def forward_return(r, h, t_day):
    """R[t] = r[t+1] + … + r[t+h]；跨到第二天的 t 记为 nan（日内预测不跨夜）。"""
    c = np.concatenate([[0.0], np.cumsum(r)])              # c[k] = r[0] + … + r[k−1]
    n = len(r)
    R = np.full(n, np.nan)
    t = np.arange(n - h)
    R[t] = c[t + h + 1] - c[t + 1]
    pos = np.arange(n) % t_day                             # 这一秒是当天的第几秒
    R[pos + h >= t_day] = np.nan                           # 往后 h 秒会跨天：不用
    return R


def ic_curve(sim, horizons):
    """每个周期 h：快特征 F_t、慢特征 S_d 各自和"往后 h 秒收益"的相关系数。h = T 时用日收益。"""
    out = []
    S_sec = sim["S"][sim["day"]]
    for h in horizons:
        if h >= sim["T"]:                                  # 一整天：用"当天收益"对"开盘前的 S"
            daily = sim["r"].reshape(sim["D"], sim["T"]).sum(1)
            out.append((h, np.nan, float(np.corrcoef(sim["S"], daily)[0, 1])))
            continue
        R = forward_return(sim["r"], h, sim["T"])
        stride = max(1, h // 10)                           # 每隔几秒取一个样本，够用又省时间
        idx = np.flatnonzero(~np.isnan(R))[::stride]
        out.append((h, float(np.corrcoef(sim["F"][idx], R[idx])[0, 1]), float(np.corrcoef(S_sec[idx], R[idx])[0, 1])))
    return out


def theory_ic(h, t_day=T, kappa_s=KAPPA_S, kappa_u=KAPPA_U, beta_f=BETA_F, phi=PHI):
    """近似的理论值：快特征的可预测部分 β·F·(1−φ^h)/(1−φ)；慢特征 κ_s·S·h/T；分母是 h 秒收益的标准差。"""
    gain_f = beta_f * (1 - phi ** h) / (1 - phi)                        # cov(F_t, h 秒收益)
    k = np.arange(1, h)
    var_sumF = h + 2 * np.sum((h - k) * phi ** k)                       # Var(F_t + … + F_{t+h−1})
    var_R = h + (kappa_s ** 2 + kappa_u ** 2) * (h / t_day) ** 2 + beta_f ** 2 * var_sumF
    return gain_f / np.sqrt(var_R), kappa_s * h / t_day / np.sqrt(var_R)


def fit_components(sim, train_days):
    """各自在自己的频率上估计参数。
    快：用逐秒数据，r_{t+1} 对 F_t 回归得 β_f；F_t 对 F_{t−1} 回归得 φ。
    慢：用日数据，当天收益对 S_d 回归得 κ_s（只有 train_days 个样本）。"""
    n = train_days * sim["T"]
    F, r = sim["F"][:n], sim["r"][:n]
    x, y = F[:-1] - F[:-1].mean(), r[1:] - r[1:].mean()
    beta_f = float(x @ y / (x @ x))
    phi = float((F[1:] - F[1:].mean()) @ (F[:-1] - F[:-1].mean()) / ((F[:-1] - F[:-1].mean()) @ (F[:-1] - F[:-1].mean())))
    daily = sim["r"][:n].reshape(train_days, sim["T"]).sum(1)
    s = sim["S"][:train_days]
    kappa_s = float((s - s.mean()) @ (daily - daily.mean()) / ((s - s.mean()) @ (s - s.mean())))
    se_kappa = float(np.std(daily - kappa_s * s, ddof=2) / np.sqrt(((s - s.mean()) ** 2).sum()))
    return {"beta_f": beta_f, "phi": phi, "kappa_s": kappa_s, "se_kappa_daily": se_kappa}


def term_structure(F, S_sec, h, p, t_day=T):
    """把两个分量的预测在周期 h 上相加。"""
    return p["beta_f"] * F * (1 - p["phi"] ** h) / (1 - p["phi"]) + p["kappa_s"] * S_sec * h / t_day


def r2_oos(y, pred):
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def samples_at(sim, h, days_range):
    """在指定的天里，每隔 h 秒取一个不重叠的样本：(F_t, S_d, 往后 h 秒收益)。"""
    R = forward_return(sim["r"], h, sim["T"])
    t = np.arange(len(R))
    keep = (~np.isnan(R)) & (t % h == 0) & (sim["day"] >= days_range[0]) & (sim["day"] < days_range[1])
    return sim["F"][keep], sim["S"][sim["day"][keep]], R[keep]


def compare_at_horizon(sim, h, train_days=200):
    """决策周期 h 秒：几种组合方式的样本外 R²（后 D − train_days 天）。"""
    Ftr, Str, Rtr = samples_at(sim, h, (0, train_days))
    Fte, Ste, Rte = samples_at(sim, h, (train_days, sim["D"]))
    res = {}
    for name, cols in [("只用快特征", [0]), ("只用慢特征", [1]), ("两个一起做 OLS", [0, 1])]:
        Xtr = np.column_stack([np.ones(len(Rtr))] + [[Ftr, Str][c] for c in cols])
        b = np.linalg.lstsq(Xtr, Rtr, rcond=None)[0]
        Xte = np.column_stack([np.ones(len(Rte))] + [[Fte, Ste][c] for c in cols])
        res[name] = r2_oos(Rte, Xte @ b)
    p = fit_components(sim, train_days)
    res["各自估计、按周期叠加"] = r2_oos(Rte, term_structure(Fte, Ste, h, p, sim["T"]))
    true = {"beta_f": BETA_F, "phi": PHI, "kappa_s": KAPPA_S}
    res["（参照）真实参数"] = r2_oos(Rte, term_structure(Fte, Ste, h, true, sim["T"]))
    return res, p


def slow_coef_precision(sim):
    """慢特征的系数：用逐秒数据（50 万个点）和用日数据（250 个点）估计，标准误几乎一样。
    逐秒回归里慢特征的系数是"每秒的漂移" κ_s/T，乘以 T 换回每天。普通 OLS 标准误把 50 万个点当独立样本，
    但慢特征一天只有一个取值，而且同一天的收益共享 U_d，所以按天聚类的标准误才对。"""
    S_sec, r, day = sim["S"][sim["day"]], sim["r"], sim["day"]
    x, y = S_sec - S_sec.mean(), r - r.mean()
    b = float(x @ y / (x @ x))
    e = y - b * x
    se_naive = float(np.sqrt(e @ e / (len(r) - 2) / (x @ x)))
    g = np.bincount(day, weights=x * e)                    # 每天的 Σ x·e
    se_cluster = float(np.sqrt((g @ g)) / (x @ x))
    daily = r.reshape(sim["D"], sim["T"]).sum(1)
    s = sim["S"] - sim["S"].mean()
    k = float(s @ (daily - daily.mean()) / (s @ s))
    se_daily = float(np.std(daily - daily.mean() - k * s, ddof=2) / np.sqrt(s @ s))
    T_ = sim["T"]
    return {"逐秒回归（普通标准误）": (b * T_, se_naive * T_), "逐秒回归（按天聚类）": (b * T_, se_cluster * T_), "日数据回归": (k, se_daily)}


def timing_markout(sim, H=60, buy_frac=0.25, days_range=(200, 250)):
    """慢信号说"今天要买"，买的时刻用快信号挑：只在 F_t 位于当天前 buy_frac 的时刻买。
    比较买入后 H 秒的价格变化（markout，越大越好）：均匀地买 vs 按快信号挑时刻买。"""
    c = np.concatenate([[0.0], np.cumsum(sim["r"])])
    t = np.arange(len(sim["r"]))
    pos = t % sim["T"]
    ok = (pos + H < sim["T"]) & (sim["day"] >= days_range[0]) & (sim["day"] < days_range[1])
    mark = np.where(ok, c[np.minimum(t + H + 1, len(c) - 1)] - c[np.minimum(t + 1, len(c) - 1)], np.nan)
    thr = np.quantile(sim["F"][ok], 1 - buy_frac)
    uniform = float(np.nanmean(mark[ok]))
    timed = float(np.nanmean(mark[ok & (sim["F"] > thr)]))
    theory = BETA_F * (1 - PHI ** H) / (1 - PHI) * float(np.mean(sim["F"][ok & (sim["F"] > thr)]))
    return {"均匀买": uniform, "按快信号挑时刻": timed, "差（理论）": theory}



def lookahead_demo(sim, h=60, train_days=200):
    """拓展：一个"日频特征"其实是收盘后才算出来的（这里就是当天的总收益）。
    按日期直接合并，第 d 天的每一秒都用到了第 d 天收盘后才知道的值；按可用时间 as-of 对齐，第 d 天只能用第 d−1 天的值。
    返回两种对齐方式下、预测往后 h 秒收益的样本内和样本外 R²。"""
    T_, D_ = sim["T"], sim["D"]
    daily = sim["r"].reshape(D_, T_).sum(1)
    R = forward_return(sim["r"], h, T_)
    t = np.arange(len(R))
    out = {}
    for name, feat in [("按日期合并（偷看）", daily), ("按可用时间对齐（前一天）", np.r_[np.nan, daily[:-1]])]:
        x = feat[sim["day"]]
        keep = (~np.isnan(R)) & (~np.isnan(x)) & (t % h == 0)
        tr = keep & (sim["day"] < train_days)
        te = keep & (sim["day"] >= train_days)
        X = np.column_stack([np.ones(tr.sum()), x[tr]])
        b = np.linalg.lstsq(X, R[tr], rcond=None)[0]
        out[name] = (r2_oos(R[tr], X @ b), r2_oos(R[te], b[0] + b[1] * x[te]))
    return out

if __name__ == "__main__":
    big = simulate(seed=3, days=2000)                     # 2000 天：看 IC 曲线时噪声小一些
    for h, icf, ics in ic_curve(big, [1, 10, 60, 300, 1000, 2000]):
        tf, ts = theory_ic(h) if h < T else (np.nan, KAPPA_S / np.sqrt(KAPPA_S ** 2 + KAPPA_U ** 2 + T))
        print(f"[2000 天] h={h:5d}  快 IC {icf:.4f}（理论 {tf:.4f}）  慢 IC {ics:.4f}（理论 {ts:.4f}）")
    sim = simulate()
    print("前 3 天的 S：", sim["S"][:3].round(3), " 前 5 秒的 F：", sim["F"][:5].round(3), " r：", sim["r"][:5].round(3))
    for h, icf, ics in ic_curve(sim, [1, 10, 60, 300, 1000, 2000]):
        tf, ts = theory_ic(h) if h < T else (np.nan, KAPPA_S / np.sqrt(KAPPA_S ** 2 + KAPPA_U ** 2 + T))
        print(f"h={h:5d}  快 IC {icf:.4f}（理论 {tf:.4f}）  慢 IC {ics:.4f}（理论 {ts:.4f}）")
    res, p = compare_at_horizon(sim, 60)
    print(p)
    for k, v in res.items():
        print(f"  {k}: {v:.4f}")
    print(slow_coef_precision(sim))
    print(timing_markout(sim))
