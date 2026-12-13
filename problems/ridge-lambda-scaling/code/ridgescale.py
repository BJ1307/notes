"""岭回归的 λ 怎么随特征个数、预测期限、目标尺度变化：模拟和推导核对。"""
import numpy as np

from ridge_cv_exam import purged_walk_forward, ridge_path_scores


def standardize(X):
    sd = X.std(0)
    sd[sd == 0] = 1
    return (X - X.mean(0)) / sd


def ridge(X, y, lam):
    """截距不惩罚：先中心化。目标 ‖y − a − Xβ‖² + λ‖β‖²。"""
    mu, ym = X.mean(0), y.mean()
    Z = X - mu
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    b = Vt.T @ (s / (s ** 2 + lam) * (U.T @ (y - ym)))
    return ym - mu @ b, b


def dof(X, lam):
    """有效自由度 Σ σᵢ²/(σᵢ² + λ)（中心化以后）。"""
    s = np.linalg.svd(X - X.mean(0), compute_uv=False)
    return float(np.sum(s ** 2 / (s ** 2 + lam)))


def kfold(n, K, rng):
    perm = rng.permutation(n)
    parts = np.array_split(perm, K)
    return [(np.setdiff1d(perm, p), np.sort(p)) for p in parts]


def select_lambda(X, y, lams, folds):
    sc = ridge_path_scores(X, y, folds, lams)
    return lams[int(np.argmin(sc))], sc


# ---------- (a) 10 个特征 → 1000 个特征 ----------

def make_base(n, rng, p=10, snr=0.5):
    X = rng.standard_normal((n, p))
    beta = rng.standard_normal(p)
    beta *= np.sqrt(snr / (beta @ beta))           # 信号方差 = snr，噪声方差 = 1
    y = X @ beta + rng.standard_normal(n)
    return X, y, beta


def representations(X, rng, p_new=1000):
    """同一份信息的几种 1000 维表示。"""
    n, p = X.shape
    reps = {"原始 10 个": X}
    reps["每个复制 100 份"] = np.repeat(X, p_new // p, axis=1)
    W = rng.standard_normal((p, p_new))
    reps["1000 个随机线性组合"] = standardize(X @ W)
    reps["10 个 + 990 个纯噪声"] = np.c_[X, rng.standard_normal((n, p_new - p))]
    return reps


def scenario_a(n=600, n_test=5000, seed=0, lams=None):
    rng = np.random.default_rng(seed)
    lams = np.logspace(-2, 6, 81) if lams is None else lams
    Xall, yall, beta = make_base(n + n_test, rng)
    reps = representations(Xall, rng)
    out = {}
    for name, R in reps.items():
        X, Xt = R[:n], R[n:]
        y, yt = yall[:n], yall[n:]
        lam, sc = select_lambda(X, y, lams, kfold(n, 5, np.random.default_rng(1)))
        a, b = ridge(X, y, lam)
        pred = a + Xt @ b
        r2 = 1 - np.mean((yt - pred) ** 2) / np.var(yt)
        out[name] = dict(lam=lam, dof=dof(X, lam), r2=r2, p=R.shape[1], curve=sc)
    return out, lams


def bayes_lambda(sigma2, tau2):
    return sigma2 / tau2


# ---------- (b) 日收益 → 月收益 ----------

def simulate_returns(T, phi, rng, sig_x=1.0, b=0.1, sig_e=1.0, n_noise=4, theta=0.0):
    """x_t 是 AR(1) 信号（持续性 φ），日收益 r_{t+1} = b x_t + e_{t+1} − θ e_t（θ > 0 是买卖价反弹那样的负自相关噪声）。另外 n_noise 个无关的 AR(1) 特征。"""
    def ar1(ph):
        z = np.empty(T)
        e = rng.standard_normal(T) * np.sqrt(1 - ph ** 2) * sig_x
        z[0] = rng.standard_normal() * sig_x
        for t in range(1, T):
            z[t] = ph * z[t - 1] + e[t]
        return z
    x = ar1(phi)
    noise = np.c_[[ar1(0.9) for _ in range(n_noise)]].T
    e = sig_e * rng.standard_normal(T)
    r = np.r_[0.0, b * x[:-1] + e[1:] - theta * e[:-1]]   # r[t] 是 t-1 到 t 的收益
    return np.c_[x, noise], r


def forward_sum(r, h):
    """y[t] = r[t+1] + … + r[t+h]；最后 h 个没有完整标签。"""
    c = np.r_[0.0, np.cumsum(r)]
    T = len(r)
    y = np.full(T, np.nan)
    y[: T - h] = c[h + 1: T + 1] - c[1: T - h + 1]
    return y


def g_factor(phi, h):
    return h if phi == 1 else (1 - phi ** h) / (1 - phi)


def bayes_ratio(phi, h):
    """λ*(h) / λ*(1) = h / g(h)²（预测部分放大 g(h) 倍，噪声方差放大 h 倍）。"""
    return h / g_factor(phi, h) ** 2


def scenario_b(phi, h, T=6000, seed=0, lams=None, step=1, b=0.1, theta=0.0):
    rng = np.random.default_rng(seed)
    lams = np.logspace(-1, 7, 81) if lams is None else lams
    X, r = simulate_returns(T, phi, rng, b=b, theta=theta)
    y = forward_sum(r, h)
    ok = ~np.isnan(y)
    idx = np.arange(T)[ok][::step]
    Xs, ys = X[idx], y[idx]
    hh = max(1, int(np.ceil(h / step)))
    folds = list(purged_walk_forward(len(ys), hh, n_folds=5))
    lam, sc = select_lambda(Xs, ys, lams, folds)
    return dict(lam=lam, dof=dof(Xs, lam), n=len(ys), curve=sc)


# ---------- (c) 目标缩放 ----------

def rescale_check(seed=0, lam=5.0, c=0.01, a=0.5):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((200, 5)); y = X @ rng.standard_normal(5) + rng.standard_normal(200)
    a0, b0 = ridge(X, y, lam)
    a1, b1 = ridge(X, c * y, lam)
    a2, b2 = ridge(X, a + c * y, lam)
    return b0, b1, b2, a0, a1, a2


def lasso_scale_check(seed=0, alpha=0.1, c=0.01):
    from sklearn.linear_model import Lasso
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((200, 5)); y = X @ np.array([1.0, 0.5, 0, 0, -0.3]) + rng.standard_normal(200)
    b0 = Lasso(alpha=alpha).fit(X, y).coef_
    b_same = Lasso(alpha=alpha).fit(X, c * y).coef_
    b_scaled = Lasso(alpha=alpha * c).fit(X, c * y).coef_
    return b0, b_same, b_scaled


# ---------- (d) 泄漏：随机 K 折 vs 清洗过的前进式 ----------

def leakage_compare(phi=0.0, h=21, T=4000, T_test=4000, seed=0, lams=None, b=0.05):
    """信号很短命（φ = 0）、目标是 21 天重叠的未来收益：随机 K 折会让相邻样本同时出现在训练和验证里。"""
    rng = np.random.default_rng(seed)
    lams = np.logspace(-1, 7, 81) if lams is None else lams
    X, r = simulate_returns(T + T_test, phi, rng, b=b, n_noise=20)
    y = forward_sum(r, h)
    Xtr, ytr = X[: T - h], y[: T - h]
    Xte, yte = X[T: T + T_test - h], y[T: T + T_test - h]
    res = {}
    for name, folds in [("随机打乱的 5 折", kfold(len(ytr), 5, np.random.default_rng(1))),
                        ("清洗过的前进式（purge = 21）", list(purged_walk_forward(len(ytr), h, n_folds=5)))]:
        lam, sc = select_lambda(Xtr, ytr, lams, folds)
        cv_r2 = 1 - sc.min() / np.var(ytr)
        a, b = ridge(Xtr, ytr, lam)
        test_r2 = 1 - np.mean((yte - a - Xte @ b) ** 2) / np.var(yte)
        res[name] = dict(lam=lam, cv_r2=cv_r2, test_r2=test_r2, dof=dof(Xtr, lam))
    return res


def scenario_b_many(phi, h, seeds=range(20), step=1, b=0.1, theta=0.0):
    """多次模拟，取被选中的 λ 的对数中位数和自由度的中位数。"""
    lam, df = [], []
    for s in seeds:
        r = scenario_b(phi, h, seed=s, step=step, b=b, theta=theta)
        lam.append(np.log10(r["lam"])); df.append(r["dof"])
    return 10 ** np.median(lam), float(np.median(df))


def noise_var(h, theta=0.0, sig_e=1.0):
    """e_{t+1} − θ e_t 加 h 天：中间的项系数 (1 − θ)，两头各一个 1 和 −θ。"""
    return sig_e ** 2 * (1 + theta ** 2 + (h - 1) * (1 - theta) ** 2) if h >= 1 else 0.0


def true_r2(phi, h, b=0.1, sig_e=1.0, theta=0.0):
    """总体上，x_t 能解释的 h 天收益方差占比（忽略未来信号创新的方差）。"""
    sig = (b * g_factor(phi, h)) ** 2
    return sig / (sig + noise_var(h, theta, sig_e))


def infl_overlap(phi, h):
    """重叠 h 天的标签做回归，系数方差相对“不重叠、同样多样本”放大的倍数：1 + 2 Σ_{k<h} (1 − k/h) φ^k。"""
    return 1 + 2 * sum((1 - k / h) * phi ** k for k in range(1, h))


def theory_ratio(phi, h, theta=0.0):
    """λ*(h) / λ*(1) ≈ [噪声方差之比] × [重叠的放大倍数] / g(h)²。"""
    return noise_var(h, theta) / noise_var(1, theta) * infl_overlap(phi, h) / g_factor(phi, h) ** 2


CASES_B = [(0.0, 0.0, "信号只管一天（φ = 0）"), (0.9, 0.0, "信号持续几周（φ = 0.9）"),
           (0.99, 0.0, "信号持续几个月（φ = 0.99）"), (0.99, 0.5, "φ = 0.99，日噪声有买卖价反弹（θ = 0.5）")]
