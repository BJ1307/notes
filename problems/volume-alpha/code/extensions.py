"""拓展：重叠样本的 t 值修正（Newey-West）、截面中性化。"""
import numpy as np


def newey_west_t(x, lags):
    """均值的 t 值，方差用 Newey-West（Bartlett 权重）修正样本自相关。lags = 0 时就是普通 t 值。"""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    n = len(x); d = x - x.mean()
    s = d @ d / n
    for j in range(1, lags + 1):
        s += 2 * (1 - j / (lags + 1)) * (d[j:] @ d[:-j]) / n
    if lags == 0:
        s = d @ d / (n - 1)
    return x.mean() / np.sqrt(s / n)


def overlap_inflation(h):
    """h 天的重叠收益，相邻样本相关系数是 (h-j)/h；均值的方差被放大的倍数 1 + 2 Σ (1 - j/h)。"""
    return 1 + 2 * sum(1 - j / h for j in range(1, h))


def neutralize(signal, z):
    """每天把信号对 z（比如对数市值）做截面回归，返回残差：和 z 不相关的那部分。"""
    out = np.full(signal.shape, np.nan)
    for t in range(signal.shape[0]):
        ok = np.isfinite(signal[t]) & np.isfinite(z)
        if ok.sum() < 3:
            continue
        A = np.column_stack([np.ones(ok.sum()), z[ok]])
        coef, *_ = np.linalg.lstsq(A, signal[t][ok], rcond=None)
        out[t, ok] = signal[t][ok] - A @ coef
    return out
