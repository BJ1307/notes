"""第 46 题：10 年日频数据，每次用 1 年训练、预测之后 1 个月，滚动向前。
画每个测试月里"目标的标准差"和"预测的标准差"：两者都随时间变化很大，而且量级差很多。为什么？怎么办？

模拟的市场：
  波动率 σ_t：对数是 AR(1)（慢慢变），中间插入一段危机（波动放大 3 倍，再慢慢回落）
  信号 f_t：AR(1)，方差为 1，和波动无关
  目标 y_t = σ_t·(β·f_{t−1} + ε_t)：昨天的信号预测今天的收益，可预测部分很小（标准化后的 R² ≈ 1.4%）
  特征：f_{t−1}（有用）、y_{t−1}、y_{t−2}（滞后收益，量级跟着波动变）、两个纯噪声
"""
from dataclasses import dataclass
from math import sqrt

import numpy as np

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)
TWO53 = 2.0 ** -53


def splitmix64(seed, n):
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        return z ^ (z >> np.uint64(31))


def normals(seed, n):
    o = splitmix64(seed, 2 * n)
    u1 = ((o[0::2] >> np.uint64(11)).astype(np.float64) + 1.0) * TWO53
    u2 = (o[1::2] >> np.uint64(11)).astype(np.float64) * TWO53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


@dataclass
class P:
    T: int = 2520            # 10 年 × 252 天
    train: int = 252         # 训练 1 年
    test: int = 21           # 测试 1 个月
    beta: float = 0.12       # 标准化后的预测强度
    rho_f: float = 0.9       # 信号的日自相关
    phi: float = 0.98        # 对数波动的日自相关
    eta: float = 0.06        # 对数波动每天的冲击大小
    crisis: tuple = (1300, 60, 3.0)   # 危机：第几天开始、持续多少天、波动放大几倍
    seed: int = 4646


def market(p: P = P()):
    """返回 (σ, f, y, 特征矩阵 X)。X 的第 t 行是预测 y_t 时能用的特征（都在 t−1 收盘时已知）。

    随机数顺序：第 t 天依次抽 5 个正态数：对数波动的冲击、信号的冲击、收益的噪声、两个噪声特征。
    """
    z = normals(p.seed, 5 * p.T).reshape(p.T, 5)
    h = np.zeros(p.T); f = np.zeros(p.T)
    h[0] = z[0, 0] * p.eta / sqrt(1 - p.phi ** 2); f[0] = z[0, 1]
    for t in range(1, p.T):
        h[t] = p.phi * h[t - 1] + p.eta * z[t, 0]
        f[t] = p.rho_f * f[t - 1] + sqrt(1 - p.rho_f ** 2) * z[t, 1]
    sigma = 0.01 * np.exp(h)
    c0, clen, cmul = p.crisis
    bump = np.zeros(p.T)
    bump[c0:] = (cmul - 1) * np.exp(-np.maximum(np.arange(p.T - c0) - clen, 0) / 40.0)   # 持续一段，再按 40 天的时间常数回落
    sigma = sigma * (1 + bump)
    y = np.zeros(p.T)
    y[1:] = sigma[1:] * (p.beta * f[:-1] + z[1:, 2])
    X = np.zeros((p.T, 5))
    X[2:, 0] = f[1:-1]                       # f_{t−1}
    X[2:, 1] = y[1:-1]                       # y_{t−1}
    X[2:, 2] = y[:-2]                        # y_{t−2}
    X[2:, 3] = z[2:, 3]                      # 噪声特征
    X[2:, 4] = z[2:, 4]
    return sigma, f, y, X


def ewma_vol(y, lam=0.94):
    """只用过去的数据估计波动：v_t² = λ·v_{t−1}² + (1−λ)·y_{t−1}²（第 t 天用到 t−1 为止）。"""
    v2 = np.zeros(len(y))
    v2[0] = 1e-4
    for t in range(1, len(y)):
        v2[t] = lam * v2[t - 1] + (1 - lam) * y[t - 1] ** 2
    return np.sqrt(v2)


def fit_predict(Xtr, ytr, Xte, ridge=0.0):
    """带截距的线性回归（ridge > 0 时对除截距外的系数加 L2 惩罚，特征先在训练集上标准化）。"""
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    A = np.column_stack([np.ones(len(Xtr)), (Xtr - mu) / sd])
    B = np.column_stack([np.ones(len(Xte)), (Xte - mu) / sd])
    M = A.T @ A
    M[1:, 1:] += ridge * len(Xtr) * np.eye(A.shape[1] - 1)
    w = np.linalg.solve(M, A.T @ ytr)
    return B @ w, w


def rolling(p: P = P(), mode="raw", ridge=0.0, coefs=None):
    """滚动训练/测试。mode = 'raw'：直接回归；'volnorm'：目标和滞后收益先除以 EWMA 波动，预测再乘回来。

    返回每个测试月的记录 (测试月起点, 目标 std, 预测 std, 理论最优预测 std, 相关系数 IC, 校准斜率)。
    """
    sigma, f, y, X = market(p)
    v = ewma_vol(y)
    start0 = max(300, p.train)                 # 前面留一段让 EWMA 和特征稳定下来
    out = []
    for s in range(start0, p.T - p.test + 1, p.test):
        tr = slice(s - p.train, s)
        te = slice(s, s + p.test)
        if mode == "volnorm":
            Xn = X.copy()
            Xn[:, 1] = X[:, 1] / v                 # 滞后收益按当时的波动标准化
            Xn[:, 2] = X[:, 2] / v
            pred_n, w = fit_predict(Xn[tr], y[tr] / v[tr], Xn[te], ridge)
            pred = pred_n * v[te]                  # 预测的是"标准化收益"，乘回当时的波动
        else:
            pred, w = fit_predict(X[tr], y[tr], X[te], ridge)
        if coefs is not None:
            coefs.append(w)                        # 每个窗口的系数（特征已标准化，第 0 个是截距）
        yt = y[te]
        oracle = sigma[te] * p.beta * f[s - 1: s + p.test - 1]   # 真正的条件期望 E[y_t | f_{t−1}]
        sy, sp = yt.std(ddof=1), pred.std(ddof=1)
        ic = float(np.corrcoef(yt, pred)[0, 1])
        slope = float(np.cov(yt, pred)[0, 1] / pred.var(ddof=1))
        out.append((s, float(sy), float(sp), float(oracle.std(ddof=1)), ic, slope))
    return out


def summary(rows):
    """把每个月的记录汇总：两种 std 的范围、比值的中位数、IC 的平均、把所有测试月拼起来的整体校准斜率。"""
    a = np.array(rows)
    return dict(sy_min=a[:, 1].min(), sy_max=a[:, 1].max(), sp_min=a[:, 2].min(), sp_max=a[:, 2].max(),
                ratio_med=float(np.median(a[:, 2] / a[:, 1])), oracle_ratio_med=float(np.median(a[:, 3] / a[:, 1])),
                ic_mean=float(a[:, 4].mean()), corr_sy_sp=float(np.corrcoef(a[:, 1], a[:, 2])[0, 1]))


def pooled_series(p: P = P(), mode="raw", ridge=0.0):
    """把所有测试月的目标和预测各拼成一条序列，返回 (yy, pp)。"""
    sigma, f, y, X = market(p)
    v = ewma_vol(y)
    ys, ps_ = [], []
    for s in range(max(300, p.train), p.T - p.test + 1, p.test):
        tr, te = slice(s - p.train, s), slice(s, s + p.test)
        if mode == "volnorm":
            Xn = X.copy(); Xn[:, 1] /= v; Xn[:, 2] /= v
            pr = fit_predict(Xn[tr], y[tr] / v[tr], Xn[te], ridge)[0] * v[te]
        else:
            pr = fit_predict(X[tr], y[tr], X[te], ridge)[0]
        ys.append(y[te]); ps_.append(pr)
    return np.concatenate(ys), np.concatenate(ps_)


def pooled(p: P = P(), mode="raw", ridge=0.0):
    """把所有测试月的预测拼成一条序列，算整体的 IC、校准斜率、样本外 R²。"""
    yy, pp = pooled_series(p, mode, ridge)
    ic = float(np.corrcoef(yy, pp)[0, 1])
    slope = float(np.cov(yy, pp)[0, 1] / pp.var(ddof=1))
    r2 = 1 - float(((yy - pp) ** 2).sum()) / float(((yy - yy.mean()) ** 2).sum())
    return dict(ic=ic, slope=slope, oos_r2=r2, ratio=float(pp.std() / yy.std()))


if __name__ == "__main__":
    for mode, ridge in [("raw", 0.0), ("volnorm", 0.0), ("volnorm", 0.05)]:
        print(mode, ridge, {k: round(v, 4) for k, v in summary(rolling(mode=mode, ridge=ridge)).items()})
        print("   pooled", {k: round(v, 4) for k, v in pooled(mode=mode, ridge=ridge).items()})
