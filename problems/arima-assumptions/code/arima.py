"""第 97 题：ARIMA 的假设、怎么检查、违反了会怎样。"""
from math import sqrt

import numpy as np
from scipy import stats

# ---------- 模拟 ----------


def arma(rng, n, phi=(), theta=(), c=0.0, sigma=1.0, burn=500, eps=None):
    """y_t = c + Σφ_i y_{t−i} + ε_t + Σθ_j ε_{t−j}。"""
    p, q = len(phi), len(theta)
    N = n + burn
    e = sigma * rng.standard_normal(N) if eps is None else np.r_[sigma * rng.standard_normal(burn), eps]
    y = np.zeros(N)
    for t in range(N):
        v = c + e[t]
        for i in range(p):
            if t - 1 - i >= 0:
                v += phi[i] * y[t - 1 - i]
        for j in range(q):
            if t - 1 - j >= 0:
                v += theta[j] * e[t - 1 - j]
        y[t] = v
    return y[burn:]


def garch_eps(rng, n, omega=0.05, alpha=0.1, beta=0.85, burn=500, dist="normal"):
    """GARCH(1,1)：σ²_t = ω + α ε²_{t−1} + β σ²_{t−1}，无条件方差 ω/(1 − α − β) = 1。"""
    N = n + burn
    z = rng.standard_normal(N) if dist == "normal" else rng.standard_t(5, N) / sqrt(5 / 3)
    e, s2 = np.zeros(N), np.zeros(N)
    s2[0] = omega / (1 - alpha - beta)
    for t in range(N):
        if t:
            s2[t] = omega + alpha * e[t - 1] ** 2 + beta * s2[t - 1]
        e[t] = sqrt(s2[t]) * z[t]
    return e[burn:], np.sqrt(s2[burn:])


# ---------- 识别：自相关和偏自相关 ----------


def acf(x, nlags=20):
    x = x - x.mean()
    g0 = x @ x / len(x)
    return np.array([1.0] + [(x[k:] @ x[:-k]) / len(x) / g0 for k in range(1, nlags + 1)])


def pacf(x, nlags=20):
    """Durbin–Levinson：由自相关递推出偏自相关。"""
    r = acf(x, nlags)
    out, phi = [1.0], np.zeros(0)
    for k in range(1, nlags + 1):
        a = (r[k] - phi @ r[1:k][::-1]) / (1 - phi @ r[1:k]) if k > 1 else r[1]
        phi = np.r_[phi - a * phi[::-1], a]
        out.append(a)
    return np.array(out)


def ljung_box(x, lags=10, dof=0):
    n = len(x)
    r = acf(x, lags)[1:]
    Q = n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, lags + 1)))
    return Q, stats.chi2.sf(Q, lags - dof)


# ---------- 估计 ----------


def ar_ols(y, p=1, robust=False):
    """y_t 对常数和 y_{t−1..t−p} 回归。robust=True 时用 White 异方差稳健标准误。"""
    Y = y[p:]
    X = np.c_[np.ones(len(Y))] if p == 0 else np.c_[np.ones(len(Y)), np.column_stack([y[p - i - 1:len(y) - i - 1] for i in range(p)])]
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ Y
    e = Y - X @ b
    k = X.shape[1]
    if robust:
        V = XtX_inv @ (X.T * e ** 2) @ X @ XtX_inv * len(Y) / (len(Y) - k)
    else:
        V = XtX_inv * (e @ e) / (len(Y) - k)
    return b, np.sqrt(np.diag(V)), e


def ic(y, pmax=8):
    """在共同的样本上比较 AR(0..pmax) 的 AIC 和 BIC。"""
    n = len(y) - pmax
    out = []
    for p in range(pmax + 1):
        _, _, e = ar_ols(y[pmax - p:], p)
        s2 = e @ e / n
        k = p + 1
        out.append((n * np.log(s2) + 2 * k, n * np.log(s2) + k * np.log(n)))
    a = np.array(out)
    return int(np.argmin(a[:, 0])), int(np.argmin(a[:, 1]))


def css_arma11(y, phi, theta, c):
    """ARMA(1,1) 的条件残差：ε_t = y_t − c − φ y_{t−1} − θ ε_{t−1}，ε_0 = 0。"""
    e = np.zeros(len(y))
    for t in range(1, len(y)):
        e[t] = y[t] - c - phi * y[t - 1] - theta * e[t - 1]
    return e[1:]


# ---------- 实验 ----------


def identification(seed=0, n=2000, nlags=12):
    rng = np.random.default_rng(seed)
    series = {
        "AR(1)，φ = 0.7": arma(rng, n, (0.7,)),
        "MA(1)，θ = 0.7": arma(rng, n, (), (0.7,)),
        "ARMA(1,1)，φ = 0.7，θ = −0.4": arma(rng, n, (0.7,), (-0.4,)),
        "随机游走": np.cumsum(rng.standard_normal(n)),
    }
    return {k: (v, acf(v, nlags), pacf(v, nlags)) for k, v in series.items()}


def unit_root(reps=5000, n=250, seed=1):
    """随机游走上做 AR(1) 回归：φ̂ 偏小，t 统计量不服从正态。"""
    rng = np.random.default_rng(seed)
    Y = np.cumsum(rng.standard_normal((reps, n)), axis=1)
    y0, y1 = Y[:, :-1], Y[:, 1:]
    m0, m1 = y0.mean(1, keepdims=True), y1.mean(1, keepdims=True)
    sxx = ((y0 - m0) ** 2).sum(1)
    phi = ((y0 - m0) * (y1 - m1)).sum(1) / sxx
    e = (y1 - m1) - phi[:, None] * (y0 - m0)
    se = np.sqrt((e ** 2).sum(1) / (n - 3) / sxx)
    t = (phi - 1) / se
    return dict(phi=phi, t=t, rej_normal=float((t < -1.645).mean()), rej_df=float((t < -2.87).mean()),
                q05=float(np.quantile(t, 0.05)), mean_phi=float(phi.mean()))


def kendall_bias(phis=(0.0, 0.5, 0.9, 0.95, 0.99), n=100, reps=4000, seed=2):
    rng = np.random.default_rng(seed)
    rows = []
    for ph in phis:
        e = rng.standard_normal((reps, n + 300))
        y = np.zeros_like(e)
        for t in range(1, e.shape[1]):
            y[:, t] = ph * y[:, t - 1] + e[:, t]
        y = y[:, 300:]
        y0, y1 = y[:, :-1], y[:, 1:]
        m0, m1 = y0.mean(1, keepdims=True), y1.mean(1, keepdims=True)
        est = ((y0 - m0) * (y1 - m1)).sum(1) / ((y0 - m0) ** 2).sum(1)
        rows.append((ph, est.mean(), ph - (1 + 3 * ph) / n, est.std()))
    return rows


def over_difference(seed=3, n=3000):
    rng = np.random.default_rng(seed)
    y = arma(rng, n, (0.3,))
    d = np.diff(y)
    th = np.linspace(-0.999, 0.5, 300)
    css = [np.mean(css_arma11(d - d.mean(), 0.3, t_, 0.0) ** 2) for t_ in th]
    half = n // 2
    # 一步预测：在前一半上估计，在后一半上预测
    b, _, _ = ar_ols(y[:half], 1)
    f_level = b[0] + b[1] * y[half - 1:-1]
    bd, _, _ = ar_ols(d[:half - 1], 1)
    f_diff = y[half - 1:-1] + bd[0] + bd[1] * d[half - 2:-1]
    return dict(acf_y=acf(y, 3), acf_d=acf(d, 3), var_y=y.var(), var_d=d.var(), theta_hat=th[int(np.argmin(css))],
                mse_level=np.mean((y[half:] - f_level) ** 2), mse_diff=np.mean((y[half:] - f_diff) ** 2))


def garch_experiment(seed=4, n=3000):
    rng = np.random.default_rng(seed)
    e, sig = garch_eps(rng, n)
    y = arma(rng, n, (0.2,), eps=e, burn=1)[: n]
    b, se, res = ar_ols(y, 1)
    s = res.std(ddof=2)
    inside = np.abs(res) < 1.96 * s                          # 用常数方差做的 95% 预测区间
    sg = sig[1:]
    q = np.quantile(sg, [1 / 3, 2 / 3])
    cov = [inside[sg < q[0]].mean(), inside[(sg >= q[0]) & (sg < q[1])].mean(), inside[sg >= q[1]].mean()]
    return dict(phi=b[1], lb_res=ljung_box(res, 10, 1), lb_sq=ljung_box(res ** 2, 10), coverage=inside.mean(), cov_terc=cov,
                y=y, sig=sig, res=res)


def garch_se(reps=600, n=1000, phi=0.2, seed=5):
    rng = np.random.default_rng(seed)
    rej = {"普通标准误": 0, "White 稳健标准误": 0}
    for _ in range(reps):
        e, _ = garch_eps(rng, n, alpha=0.2, beta=0.75)
        y = arma(rng, n, (phi,), eps=e, burn=1)[: n]
        for k, rob in (("普通标准误", False), ("White 稳健标准误", True)):
            b, se, _ = ar_ols(y, 1, robust=rob)
            rej[k] += abs((b[1] - phi) / se[1]) > 1.96
    return {k: v / reps for k, v in rej.items()}


def fat_tails(seed=6, n=200000, df=3):
    rng = np.random.default_rng(seed)
    z = rng.standard_t(df, n) / sqrt(df / (df - 2))           # 方差为 1 的 t 分布
    return {lv: float((np.abs(z) < stats.norm.ppf(0.5 + lv / 2)).mean()) for lv in (0.68, 0.95, 0.99, 0.999)}


def level_shift(reps=300, n=400, seed=7, shift=5.0):
    """平稳的 AR(1)，中间均值跳一次：看起来像单位根（Perron 1989）。"""
    from statsmodels.tsa.stattools import adfuller
    rng = np.random.default_rng(seed)
    out = {"没有跳": [], "均值中途跳 5": []}
    phis = {"没有跳": [], "均值中途跳 5": []}
    for _ in range(reps):
        y = arma(rng, n, (0.5,))
        for k, s in (("没有跳", 0.0), ("均值中途跳 5", shift)):
            z = y + s * (np.arange(n) >= n // 2)
            out[k].append(adfuller(z, maxlag=4, autolag=None, regression="c", result_object=False)[1] > 0.05)
            phis[k].append(ar_ols(z, 1)[0][1])
    return {k: (np.mean(out[k]), np.mean(phis[k])) for k in out}


def ic_selection(reps=300, n=300, seed=8):
    rng = np.random.default_rng(seed)
    ca, cb = np.zeros(9, int), np.zeros(9, int)
    for _ in range(reps):
        y = arma(rng, n, (0.5, -0.3))
        a, b = ic(y, 8)
        ca[a] += 1; cb[b] += 1
    return ca, cb


def break_forecast(seed=9, n=2000, window=300):
    """AR 系数在中途从 0.6 变成 −0.2：全样本估计 vs 滚动窗口。"""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    y = np.zeros(n)
    for t in range(1, n):
        ph = 0.6 if t < n // 2 else -0.2
        y[t] = ph * y[t - 1] + e[t]
    b_full, _, _ = ar_ols(y, 1)
    test = np.arange(int(n * 0.75), n)
    f_exp, f_roll = [], []
    for t in test:
        b1, _, _ = ar_ols(y[:t], 1)
        b2, _, _ = ar_ols(y[t - window:t], 1)
        f_exp.append(b1[0] + b1[1] * y[t - 1]); f_roll.append(b2[0] + b2[1] * y[t - 1])
    return dict(phi_full=b_full[1], mse_exp=np.mean((y[test] - f_exp) ** 2), mse_roll=np.mean((y[test] - f_roll) ** 2),
                mse_true=np.mean((y[test] - (-0.2) * y[test - 1]) ** 2))


# ---------- 拓展 ----------

def roll_spread(seed=10, n=200000, s=0.10, sigma=0.02):
    """拓展 1：有效价格是随机游走（每步标准差 sigma），成交价 = 有效价格 ± 半个价差（买卖方向随机）。
    返回成交价变化的一阶自协方差、一阶自相关、Roll 估计的价差 2·sqrt(−γ1)。"""
    rng = np.random.default_rng(seed)
    m = np.cumsum(sigma * rng.standard_normal(n))
    q = rng.choice([-1.0, 1.0], n)
    dp = np.diff(m + q * s / 2)
    x = dp - dp.mean()
    g1 = (x[1:] @ x[:-1]) / len(x)
    return dict(g1=g1, rho1=acf(dp, 1)[1], s_hat=2 * sqrt(-g1), s=s, sigma=sigma)


def garch_interval_fix(seed=4, n=3000, lam=0.94):
    """拓展 2：第 3 问那条序列。三种 95% 区间按真实条件波动分三等份的覆盖率：
    常数宽度、EWMA 估计的 σ̂ₜ（只用过去的残差）、真实的 σₜ。"""
    G = garch_experiment(seed, n)
    res, sg = G["res"], G["sig"][1:]
    s2 = np.empty(len(res))
    s2[0] = res.var()
    for t in range(1, len(res)):
        s2[t] = lam * s2[t - 1] + (1 - lam) * res[t - 1] ** 2
    q = np.quantile(sg, [1 / 3, 2 / 3])
    bins = [sg < q[0], (sg >= q[0]) & (sg < q[1]), sg >= q[1]]
    out = {}
    for name, width in [("常数宽度", np.full(len(res), res.std(ddof=2))), ("EWMA 估计的 σ̂ₜ（λ = 0.94）", np.sqrt(s2)), ("真实的 σₜ", sg)]:
        inside = np.abs(res) < 1.96 * width
        out[name] = [float(inside[b].mean()) for b in bins] + [float(inside.mean())]
    return out
