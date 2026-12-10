"""第 25 题：在 500 只股票上验证一个日频收益预测信号，需要多少数据。

核心关系（推导见讲义）：
    每天算一个截面 IC_t（信号和第二天收益的相关系数），对 T 天取平均。
    t = mean(IC) / sd(IC) × √T
    要让 t 超过门槛 c、并且有 1 − β 的把握做到（检验力），需要
        T ≈ ((c + z_β) · sd(IC) / IC)²
    股票互相独立时 sd(IC) ≈ 1/√N；有共同因子、信号没有中性化时会大很多。
    换成组合的 Sharpe：t = SR × √年数，所以年数 ≈ ((c + z_β) / SR)²。
"""
import numpy as np
from scipy.stats import norm


# ---------- 模拟一个 500 只股票的面板 ----------

def simulate_panel(N=500, T=500, ic=0.02, n_ind=10, seed=0, ind_tilt=0.0, beta_tilt=0.0, persist=0.0,
                   mkt_vol=0.010, ind_vol=0.008, idio_vol=0.020):
    """每天的收益 = β_i × 市场 + 行业因子 + 个股噪声 + a × 昨天信号里"真有用"的那部分。

    真有用的部分 u 每天重新抽（标准正态），和行业、β 无关；a = IC·σ/√(1 − IC²)，σ 是个股噪声的波动，
    所以如果收益里只有个股噪声，u 的截面 IC 期望就是 ic。
    实际拿到的信号还可能带着两种**和收益无关、但长期不变的倾斜**：
        ind_tilt：某些行业的信号一直偏高（比如"能源股总是被打高分"），
        beta_tilt：高 β 的股票信号一直偏高。
    信号 = √(1 − ind_tilt² − beta_tilt²)·u + ind_tilt·(行业的固定分数) + beta_tilt·(标准化的 β)。
    persist > 0 时，u 不是每天重新抽，而是 AR(1)：u_t = φ·u_{t−1} + √(1 − φ²)·新的随机数（信号变化慢，比如基本面信号）。
    返回 dict(signal, ret, ind, beta, a)，signal[t] 用来预测 ret[t]（已经错开一天）。
    """
    rng = np.random.default_rng(seed)
    ind = rng.integers(0, n_ind, N)                          # 每只股票属于哪个行业
    beta = rng.normal(1.0, 0.3, N)                           # 市场 beta
    a = ic * idio_vol / np.sqrt(1 - ic ** 2)                 # 真信号的收益系数
    u = rng.standard_normal((T, N))                          # 真信号：前一天收盘时就知道
    for t in range(1, T):                                    # persist = 0 时这一步什么都不改
        u[t] = persist * u[t - 1] + np.sqrt(1 - persist ** 2) * u[t]
    ind_score = rng.standard_normal(n_ind)                   # 每个行业一个固定的"偏好分"
    zb = (beta - beta.mean()) / beta.std()                   # 标准化的 β
    w0 = np.sqrt(1 - ind_tilt ** 2 - beta_tilt ** 2)
    signal = w0 * u + ind_tilt * ind_score[ind] + beta_tilt * zb
    mkt = rng.normal(0, mkt_vol, T)                          # 每天的市场收益
    indf = rng.normal(0, ind_vol, (T, n_ind))                # 每天每个行业的收益
    eps = rng.normal(0, idio_vol, (T, N))                    # 个股噪声
    ret = mkt[:, None] * beta + indf[:, ind] + eps + a * u
    return dict(signal=signal, ret=ret, ind=ind, beta=beta, a=a)


def neutralize_beta(x, beta):
    """每天把信号对 β 做截面回归，取残差：去掉信号里和 β 成比例的部分。"""
    zb = beta - beta.mean()
    xc = x - x.mean(1, keepdims=True)
    coef = xc @ zb / (zb @ zb)
    return xc - coef[:, None] * zb


def neutralize(x, ind):
    """每天在每个行业内部减去均值：去掉信号里"整个行业一起高或一起低"的部分。"""
    out = x.copy()
    for g in np.unique(ind):
        c = ind == g
        out[:, c] -= x[:, c].mean(1, keepdims=True)
    return out


# ---------- 每天的 IC 和各种 t 值 ----------

def daily_ic(signal, ret):
    """逐日截面皮尔逊相关系数：先在截面上去均值、标准化，再求平均乘积。"""
    s = signal - signal.mean(1, keepdims=True)
    r = ret - ret.mean(1, keepdims=True)
    return (s * r).sum(1) / np.sqrt((s ** 2).sum(1) * (r ** 2).sum(1))


def t_stat(x):
    """均值的 t 值：mean / (sd / √T)，假设每天的 IC 互相独立。"""
    x = np.asarray(x, float)
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))


def newey_west_t(x, lags):
    """相邻几天的 IC 相关（比如用 5 天收益、每天都算一次）时，用 Newey-West 修正标准误。

    长期方差 = γ_0 + 2 Σ_{k=1..L} (1 − k/(L+1)) γ_k，γ_k 是滞后 k 的自协方差（Bartlett 权重保证结果非负）。
    """
    x = np.asarray(x, float)
    T = len(x)
    d = x - x.mean()
    lrv = d @ d / T
    for k in range(1, lags + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / T
    return x.mean() / np.sqrt(lrv / T)


# ---------- 需要多少天：公式 ----------

def required_days(ic, sd_ic, t_crit=1.96, power=None):
    """power=None：期望的 t 值正好等于 t_crit 需要的天数 (t_crit·sd/IC)²（只有一半的把握）。
    power=0.8：有 80% 的把握让 t 超过 t_crit，需要 ((t_crit + z_0.8)·sd/IC)²，z_0.8 ≈ 0.84。"""
    z = t_crit + (norm.ppf(power) if power else 0.0)
    return (z * sd_ic / ic) ** 2


def power_curve(ic, sd_ic, T, t_crit=1.96):
    """T 天以后 |t| 超过 t_crit、并且方向正确的概率：t 近似服从 N(IC·√T/sd, 1)。"""
    mu = ic * np.sqrt(np.asarray(T, float)) / sd_ic
    return norm.sf(t_crit - mu)


def years_for_sharpe(sr, t_crit=1.96, power=None):
    """组合年化 Sharpe 为 sr 时，t = sr·√年数，所以年数 = ((t_crit + z_β)/sr)²。"""
    z = t_crit + (norm.ppf(power) if power else 0.0)
    return (z / sr) ** 2


def min_track_record(sr, sr_star=0.0, skew=0.0, kurt=3.0, alpha=0.05):
    """Bailey 和 López de Prado 的最短记录长度（单位：期数，sr 用同一频率）：

    n* = 1 + [1 − γ3·SR + (γ4 − 1)/4·SR²] · (z_α / (SR − SR*))²，γ4 是峰度（正态分布为 3）。
    中括号是样本 Sharpe 的方差修正项：负偏、厚尾都会让需要的长度变长。
    """
    z = norm.ppf(1 - alpha)
    return 1 + (1 - skew * sr + (kurt - 1) / 4 * sr ** 2) * (z / (sr - sr_star)) ** 2


def sharpe_from_ic(ic, n_eff, days=252):
    """主动管理基本定律：日 Sharpe ≈ IC·√N_eff，年化再乘 √252（不含成本）。"""
    return ic * np.sqrt(n_eff) * np.sqrt(days)
