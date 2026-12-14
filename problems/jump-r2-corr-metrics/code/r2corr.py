"""第 351 题的核对和画图：R^2 与相关系数、四个指标、相关系数对量级不敏感的两面、价格水平与收益率。"""
import numpy as np


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def ols_fit(x, y, intercept=True):
    """一元回归。返回 (截距, 斜率, 拟合值)。intercept=False 时截距固定为 0。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if intercept:
        b = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
        a = y.mean() - b * x.mean()
    else:
        a, b = 0.0, np.sum(x * y) / np.sum(x * x)
    return a, b, a + b * x


def toy():
    """背景里手算用的 4 个点。"""
    return np.array([0.0, 1, 2, 3]), np.array([1.0, 1, 3, 3])


def r2_equals_r(n=200, seeds=20):
    """带截距时 R^2 与 r^2 之差（应为机器精度），不带截距时的差。"""
    out = []
    for s in range(seeds):
        rng = np.random.default_rng(s)
        x = rng.normal(2, 1, n)
        y = 3 + 0.5 * x + rng.normal(0, 1, n)
        _, _, f1 = ols_fit(x, y)
        _, _, f0 = ols_fit(x, y, intercept=False)
        out.append((r2(y, f1) - corr(x, y) ** 2, r2(y, f0) - corr(x, y) ** 2))
    return np.array(out)


def multi_ols_max_corr(n=500, p=5, trials=20000, seed=0):
    """多元 OLS 的拟合值和 y 的相关系数，对比随机方向 w 的 corr(Xw, y) 的最大值。"""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = X @ rng.normal(size=p) * 0.3 + rng.normal(size=n)
    Xc = np.column_stack([np.ones(n), X])
    beta = np.linalg.lstsq(Xc, y, rcond=None)[0]
    fit = Xc @ beta
    W = rng.normal(size=(trials, p))
    cs = np.array([corr(X @ w, y) for w in W])
    return dict(r2=r2(y, fit), corr_ols=corr(fit, y), best_random=cs.max())


def recalibrate(f, y):
    """对任意预测 f 做最好的仿射修正 a + b f（在同一批数据上），返回修正后的 R^2。"""
    _, _, g = ols_fit(f, y)
    return r2(y, g)


def metric_rows(n=2000, seed=0):
    """同一个信号的几种变形：MSE、MAE、R^2、相关系数。"""
    rng = np.random.default_rng(seed)
    s = rng.normal(size=n)
    y = 0.3 * s + rng.normal(size=n)
    base = 0.3 * s
    preds = {
        "校准好的预测 0.3s": base,
        "放大 3 倍 0.9s": 3 * base,
        "整体加 0.5": base + 0.5,
        "全部猜 0": np.zeros(n),
        "符号反了 −0.3s": -base,
    }
    rows = {}
    for k, p in preds.items():
        rows[k] = dict(MSE=np.mean((y - p) ** 2), MAE=np.mean(np.abs(y - p)), R2=r2(y, p),
                       corr=corr(p, y) if np.std(p) > 0 else np.nan)
    return rows


def outlier_effect(n=500, seed=1):
    """一个离群点对相关系数、MSE、MAE 的影响。"""
    rng = np.random.default_rng(seed)
    s = rng.normal(size=n)
    y = 0.3 * s + rng.normal(size=n)
    p = 0.3 * s
    y2, p2 = y.copy(), p.copy()
    y2[0], p2[0] = -30.0, 3.0
    return dict(corr=(corr(p, y), corr(p2, y2)), mse=(np.mean((y - p) ** 2), np.mean((y2 - p2) ** 2)),
                mae=(np.mean(np.abs(y - p)), np.mean(np.abs(y2 - p2))))


def cross_section(n_days=500, n_stocks=100, ic=0.05, seed=2):
    """情景 A：每天按预测做多空、总仓位归一。预测乘任何正数，组合和盈亏都不变。"""
    rng = np.random.default_rng(seed)
    s = rng.normal(size=(n_days, n_stocks))
    r = 0.01 * (ic * s + np.sqrt(1 - ic ** 2) * rng.normal(size=(n_days, n_stocks)))
    out = {}
    for c in (0.1, 1.0, 10.0):
        p = c * s
        w = p - p.mean(1, keepdims=True)
        w = w / np.abs(w).sum(1, keepdims=True)
        out[c] = dict(corr=corr(p.ravel(), r.ravel()), pnl=float((w * r).sum(1).sum()))
    return out


def bias_case():
    """情景 B1：预测整体偏多，市场整体下跌。相关系数为正，按预测下注却亏钱。"""
    y = np.array([-3.0, -2, -1, 0, 1])          # 5 天的收益（%）
    p = np.array([0.5, 1.0, 1.5, 2.0, 2.5])      # 预测（%），排序完全对，但整体偏多
    pnl = float(np.sum(p * y))
    n = len(y)
    cov = np.mean((p - p.mean()) * (y - y.mean()))
    return dict(y=y, p=p, corr=corr(p, y), pnl=pnl, n_cov=n * cov, n_means=n * p.mean() * y.mean())


def cost_case(n=20000, ic=0.1, cost=0.001, seed=3):
    """情景 B2：只在 |预测| 超过成本时交易（仓位 = 符号），预测乘不同倍数。"""
    rng = np.random.default_rng(seed)
    s = rng.normal(size=n)
    sig = 0.01
    r = sig * (ic * s + np.sqrt(1 - ic ** 2) * rng.normal(size=n))
    calib = ic * sig * s                       # 校准好的预测：E[r | s]
    out = {}
    for c in (0.3, 0.7, 1.0, 1.5, 3.0, 10.0):
        p = c * calib
        pos = np.sign(p) * (np.abs(p) > cost)
        out[c] = dict(corr=corr(p, r), trades=float(np.mean(pos != 0)),
                      pnl_bp=float(np.mean(pos * r - np.abs(pos) * cost) * 1e4))
    return out


def price_vs_return(n=1000, seed=4, P0=100.0, sigma=0.01, ic=0.05):
    """价格水平和收益率。返回：拿今天价格当明天预测时两种尺度的 R^2；一个弱信号在两种尺度上的 R^2；误差随价格水平的变化。"""
    rng = np.random.default_rng(seed)
    s = rng.normal(size=n)
    ret = sigma * (ic * s + np.sqrt(1 - ic ** 2) * rng.normal(size=n))
    P = P0 * np.exp(np.concatenate([[0], np.cumsum(ret)]))
    today, tomorrow = P[:-1], P[1:]
    real_ret = tomorrow / today - 1
    naive = today
    good_ret = ic * sigma * s
    good_price = today * (1 + good_ret)
    out = dict(
        level_r2_naive=r2(tomorrow, naive), level_r2_signal=r2(tomorrow, good_price),
        ret_r2_naive=r2(real_ret, np.zeros(n)), ret_r2_signal=r2(real_ret, good_ret),
        P=P,
    )
    return out


def hetero(seed=5, n=4000):
    """多只价格不同的股票：价格误差的大小正比于价格，收益率误差不随价格变。"""
    rng = np.random.default_rng(seed)
    price = rng.choice([10.0, 100.0, 1000.0], n)
    ret = rng.normal(0, 0.02, n)
    err_price = price * ret                    # 用“今天价格”预测明天价格的误差
    return {p: (float(np.std(err_price[price == p])), float(np.std(ret[price == p]))) for p in (10.0, 100.0, 1000.0)}


def market_residual(n=2000, beta=1.2, seed=6, ic=0.1):
    """第二种读法：相对大盘的涨跌。原始收益里大盘那部分预测不了，扣掉后信号的相关系数变高。"""
    rng = np.random.default_rng(seed)
    m = rng.normal(0, 0.012, n)
    s = rng.normal(size=n)
    eps = 0.01 * (ic * s + np.sqrt(1 - ic ** 2) * rng.normal(size=n))
    r = beta * m + eps
    return dict(corr_raw=corr(s, r), corr_resid=corr(s, r - beta * m))
