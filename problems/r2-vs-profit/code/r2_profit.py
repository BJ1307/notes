"""第 24 题：为什么 R² 更高的模型，交易起来反而可能赚得更少？

R² 衡量的是"预测值在平方误差意义下离真实收益多近"；交易利润取决于"按预测下的仓位"和收益的乘积，
再减去交易成本。两者在下面几种情况下会分开，每一种都用一个模拟演示（数据是模拟的，数字只说明机制）：
  1. 预测的是交易不了的那部分（比如整个市场），市场中性的组合用不上；
  2. 预测值的"大小"不对：R² 惩罚大小，仓位只看排序（缩放不改变利润）；
  3. 换手：变化快的信号 R² 可能更高，但交易成本把利润吃掉；
  4. 过拟合：样本内 R² 很高，样本外一塌糊涂。
"""
import numpy as np


# ---------------- 指标 ----------------

def r2(pred, y):
    """R² = 1 − Σ(y − pred)² / Σ y²（所有股票、所有天放在一起算）。
    基准是"永远预测 0"，而不是"永远预测样本平均"：收益的样本平均本身很不准，用它当基准会把运气算进来
    （Gu, Kelly, Xiu 2020 也这样定义）。预测比"永远猜 0"还差时为负。"""
    pred, y = np.ravel(pred), np.ravel(y)
    return 1.0 - np.sum((y - pred) ** 2) / np.sum(y ** 2)


def daily_ic(pred, y):
    """每天的截面相关系数（预测和收益），返回平均值。只看排序和方向，不看大小。"""
    out = []
    for p, r in zip(pred, y):
        if np.std(p) > 0:
            out.append(np.corrcoef(p, r)[0, 1])
    return float(np.mean(out)) if out else 0.0


def long_short_weights(pred):
    """市场中性、总仓位为 1 的权重：每天把预测减去截面均值，再除以绝对值之和。
    这样做多的和做空的金额相等（中性），而且把预测整体放大或缩小都得到同样的权重。"""
    d = pred - pred.mean(1, keepdims=True)
    d[np.ptp(pred, axis=1) == 0] = 0.0                     # 当天所有股票预测都一样：没有截面信息，不下注
    gross = np.abs(d).sum(1, keepdims=True)
    return np.divide(d, gross, out=np.zeros_like(d), where=gross > 0)


def backtest(weights, y, cost=0.0):
    """每天的盈亏 = Σ 权重 × 收益 − 成本 × 换手。换手 = Σ |今天权重 − 昨天权重|（第一天从空仓开始）。
    返回 (每天净盈亏, 每天换手)。cost 用收益的单位（0.0005 = 5 个基点）。"""
    prev = np.vstack([np.zeros((1, weights.shape[1])), weights[:-1]])
    turnover = np.abs(weights - prev).sum(1)
    pnl = (weights * y).sum(1) - cost * turnover
    return pnl, turnover


def sharpe(pnl, periods=252):
    """年化 Sharpe = 日均盈亏 / 日盈亏标准差 × √252。"""
    s = pnl.std(ddof=1)
    return float(pnl.mean() / s * np.sqrt(periods)) if s > 0 else 0.0


# ---------------- 模拟 ----------------

def simulate(T=1500, N=100, mkt_pred=0.002, idio_pred=0.0003, rho=0.0, seed=0):
    """收益 = 市场部分 + 个股可预测部分 + 噪声。
    市场部分 m_t = mkt_pred·x_t + 噪声：x_t 是事先知道的变量（比如某个宏观指标），能预测整个市场；
    个股可预测部分 s_it = idio_pred·z_it：z 是事先知道的个股信号，rho 是它每天的自相关（越大变化越慢）。"""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, T)
    m = mkt_pred * x + rng.normal(0, 0.012, T)
    z = np.zeros((T, N)); z[0] = rng.normal(0, 1, N)
    for t in range(1, T):
        z[t] = rho * z[t - 1] + np.sqrt(1 - rho ** 2) * rng.normal(0, 1, N)   # 方差始终是 1
    y = m[:, None] + idio_pred * z + rng.normal(0, 0.02, (T, N))
    return dict(x=x, z=z, m=m, y=y)


def overfit_demo(T=1500, N=100, n_noise=100, seed=0):
    """1 个真信号 + n_noise 个毫无用处的特征。前一半训练（普通最小二乘）、后一半测试。
    返回 {模型: (训练集 R², 测试集 R², 测试集 Sharpe)}，两个模型：只用真信号 / 真信号加全部噪声特征。"""
    rng = np.random.default_rng(seed + 100)
    S = simulate(T, N, mkt_pred=0.0, seed=seed)
    y = S["y"] - S["y"].mean(1, keepdims=True)                       # 只看截面：去掉每天所有股票共同的部分
    F = np.concatenate([S["z"][..., None], rng.normal(0, 1, (T, N, n_noise))], axis=2)
    h = T // 2
    out = {}
    for name, cols in [("只用真信号", [0]), (f"真信号 + {n_noise} 个噪声特征", list(range(n_noise + 1)))]:
        coef = np.linalg.lstsq(F[:h, :, cols].reshape(-1, len(cols)), y[:h].ravel(), rcond=None)[0]
        p_tr, p_te = F[:h, :, cols] @ coef, F[h:, :, cols] @ coef
        pnl, _ = backtest(long_short_weights(p_te), y[h:])
        out[name] = (r2(p_tr, y[:h]), r2(p_te, y[h:]), sharpe(pnl))
    return out
