"""第 23 题：估计一只股票的市场 beta 和行业 beta。

模型：r_i = a + β_m·市场 + β_ind·(行业里和市场无关的那部分) + 个股噪声。
难点：行业指数本身就含有很多市场成分，直接把市场和行业指数一起放进回归会严重共线；
另外还有：不同步交易（价格反应慢一天）、厚尾和异常值、beta 随时间变化、估计误差。

模拟数据里真实 beta 已知，所以能直接比较各种估计方法离真值多远。数字不代表真实市场。
"""
import numpy as np


# ---------------- 最小二乘工具 ----------------

def ols(y, X, w=None):
    """带权最小二乘：min Σ w_t (y_t − X_t b)²。X 的第一列应当是常数 1（截距）。返回系数 b。
    做法：每一行乘 √w，再用普通最小二乘（lstsq 内部用 SVD，比直接解正规方程稳定）。"""
    if w is not None:
        sw = np.sqrt(w)
        y, X = y * sw, X * sw[:, None]
    return np.linalg.lstsq(X, y, rcond=None)[0]


def ols_beta(r, m):
    """市场模型 r_t = a + β m_t + e_t 的 β，等于 Cov(r, m) / Var(m)。"""
    return ols(r, np.column_stack([np.ones_like(m), m]))[1]


def beta_se(r, m):
    """β 的标准误：残差标准差 / (m 的标准差 × √T)。用来做 Vasicek 收缩。"""
    X = np.column_stack([np.ones_like(m), m])
    b = ols(r, X)
    e = r - X @ b
    s2 = e @ e / (len(r) - 2)                                    # 残差方差，自由度 T − 2
    return np.sqrt(s2 / ((m - m.mean()) @ (m - m.mean())))


def ewma_beta(r, m, halflife=90):
    """指数加权：越新的数据权重越大，权重 = 0.5^(距今天数 / 半衰期)。"""
    age = np.arange(len(r))[::-1]                                # 最后一天 age = 0
    w = 0.5 ** (age / halflife)
    return ols(r, np.column_stack([np.ones_like(m), m]), w)[1]


def slope_winsorized_beta(r, m, lo=-2.0, hi=4.0, decay=None):
    """Welch (2022)：先把每天的个股收益截断在 [lo·m, hi·m] 之间（m < 0 时上下界对调），再做（可选加权的）回归。
    道理：beta 基本不会小于 −2、也不会大于 4，超出这个范围的那天多半是个股消息造成的异常值。"""
    a, b = lo * m, hi * m
    r_w = np.clip(r, np.minimum(a, b), np.maximum(a, b))
    w = None if decay is None else np.exp(-decay * np.arange(len(r))[::-1])
    return ols(r_w, np.column_stack([np.ones_like(m), m]), w)[1]


def dimson_beta(r, m, k=1):
    """Dimson (1979)：r_t 对 m_{t-k}, …, m_t, …, m_{t+k} 回归，把所有斜率加起来。
    价格反应慢的股票（不同步交易），今天的市场变动有一部分要到明天才反映出来，只用当天的 m 会低估 beta。"""
    T = len(r)
    cols = [np.ones(T - 2 * k)] + [m[k + j:T - k + j] for j in range(-k, k + 1)]
    b = ols(r[k:T - k], np.column_stack(cols))
    return b[1:].sum()


def blume(b):
    """Blume (1971) 的经验调整：beta 有回到 1 的倾向，所以往 1 拉三分之一。"""
    return 0.67 * b + 0.33


def vasicek(b, se, prior_mean, prior_var):
    """Vasicek (1973) 贝叶斯收缩：估计越不准（se 越大），越往先验（比如同行业的平均 beta）拉。
    权重 = 先验方差 / (先验方差 + 估计误差的方差)。"""
    w = prior_var / (prior_var + se ** 2)
    return w * b + (1 - w) * prior_mean


def industry_betas(r, m, ind, orthogonalize=True):
    """同时估计市场 beta 和行业 beta。
    orthogonalize=True：先把行业指数对市场回归，取残差 u（行业里和市场无关的部分），再让 r 对 [m, u] 回归。
       这样市场 beta 就是总的市场暴露（和只对 m 回归的结果完全相同），行业 beta 是对"行业自己的因子"的暴露。
    orthogonalize=False：r 直接对 [m, 行业指数] 回归（共线，市场系数的含义变成"控制行业以后"的部分）。"""
    if orthogonalize:
        c = ols(ind, np.column_stack([np.ones_like(m), m]))
        ind = ind - (c[0] + c[1] * m)
    b = ols(r, np.column_stack([np.ones_like(m), m, ind]))
    return b[1], b[2]


# ---------------- 模拟数据 ----------------

def simulate(n_ind=8, per_ind=25, T=1250, seed=0):
    rng = np.random.default_rng(seed)
    N = n_ind * per_ind
    ind_of = np.repeat(np.arange(n_ind), per_ind)                # 每只股票属于哪个行业
    ind_mean_beta = np.linspace(0.6, 1.4, n_ind)                 # 各行业的平均市场 beta：从公用事业式的 0.6 到科技式的 1.4
    beta0 = ind_mean_beta[ind_of] + rng.normal(0, 0.2, N)        # 每只股票的长期市场 beta
    gamma = rng.normal(1.0, 0.3, N)                              # 对本行业因子的暴露（行业 beta）
    m = rng.normal(0.0003, 0.01, T)                              # 市场收益
    f = rng.normal(0.0, 0.007, (T, n_ind))                       # 行业因子，和市场独立
    drift = np.zeros(N); beta_t = np.zeros((T, N))
    for t in range(T):                                           # beta 随时间慢慢漂移（AR(1)，均值回到长期值）
        drift = 0.995 * drift + rng.normal(0, 0.01, N)
        beta_t[t] = beta0 + drift
    eps = 0.012 * rng.standard_t(3, (T, N)) / np.sqrt(3.0)       # 厚尾的个股噪声（t 分布，自由度 3）
    eps += (rng.random((T, N)) < 4 / 250) * rng.normal(0, 0.06, (T, N))   # 一年约 4 次的个股大消息（比如财报）
    true = beta_t * m[:, None] + gamma * f[:, ind_of] + eps      # 真实收益
    stale = rng.random(N) < 0.2                                  # 20% 的股票交易不活跃：价格只反映 60% 当天的变动
    obs = true.copy()
    obs[1:, stale] = 0.6 * true[1:, stale] + 0.4 * true[:-1, stale]
    return dict(r=obs, m=m, ind_of=ind_of, beta_t=beta_t, gamma=gamma, stale=stale, n_ind=n_ind)


def industry_index(r, ind_of, exclude=None):
    """行业指数：同行业股票收益的等权平均。exclude 给出某只股票的编号时，算的是"除了它自己"的行业指数，
    否则这只股票自己的噪声也在指数里，会让它的行业 beta 被高估（行业很小时尤其严重）。"""
    k = ind_of[exclude] if exclude is not None else None
    out = {}
    for g in np.unique(ind_of):
        cols = np.flatnonzero(ind_of == g)
        if exclude is not None and g == k:
            cols = cols[cols != exclude]
        out[g] = r[:, cols].mean(1)
    return out if exclude is None else out[k]
