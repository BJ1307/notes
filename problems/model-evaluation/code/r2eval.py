"""第 73 题：怎么判断一个模型 / 假设好不好；用 R² 当评估准则有什么问题。

几个模拟（随机数用 splitmix64 + Box–Muller，结果可以逐位复现）：
  noise_regressors   往回归里加 k 个纯噪声变量：样本内 R² 一直涨，调整 R² 在 0 附近，样本外 R² 变成负的
  range_restriction  同一个真实关系 y = x + 噪声，只看 |x| 小的样本，R² 大幅下降，但斜率不变
  spurious           两条互相独立的随机游走做回归：R² 经常很大、t 值远超 2；改用差分就正常了
  timing_sharpe      R² 只有 1% 的日收益预测，按预测值下注，年化夏普有多大
  outlier_effect     一个离群点能把 R² 从接近 0 拉到很高
"""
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


def ols_fit(X, y):
    """带截距的 OLS：返回系数（第一个是截距）和样本内 R² = 1 − SSE/SST。"""
    Xc = np.column_stack([np.ones(len(y)), X])
    b = np.linalg.lstsq(Xc, y, rcond=None)[0]
    r = y - Xc @ b
    return b, 1.0 - (r @ r) / np.sum((y - y.mean()) ** 2)


def oos_r2(y_test, pred, benchmark):
    """样本外 R²：和"用训练集均值预测"相比，误差减少了多少。可以是负数（还不如均值）。"""
    return 1.0 - np.sum((y_test - pred) ** 2) / np.sum((y_test - benchmark) ** 2)


def noise_regressors(n, k, reps, seed, beta=0.3):
    """y = beta·x + 噪声，再加 k 个和 y 无关的噪声变量。训练 n 个、测试 n 个。返回三个 R² 的平均。"""
    out = np.zeros(3)
    for r in range(reps):
        z = normals(seed + r, 2 * n * (k + 2)).reshape(2 * n, k + 2)   # 每行：x，k 个噪声，误差
        X, eps = z[:, : k + 1], z[:, k + 1]
        y = beta * X[:, 0] + eps
        tr, te = slice(0, n), slice(n, 2 * n)
        b, r2 = ols_fit(X[tr], y[tr])
        p = k + 1
        adj = 1 - (1 - r2) * (n - 1) / (n - p - 1)
        pred = b[0] + X[te] @ b[1:]
        out += [r2, adj, oos_r2(y[te], pred, y[tr].mean())]
    return out / reps


def range_restriction(n, seed, cut=0.5):
    """全样本和只保留 |x| < cut 的样本：斜率几乎一样，R² 差很多。"""
    z = normals(seed, 2 * n).reshape(2, n)
    x, y = z[0], z[0] + z[1]
    b_all, r2_all = ols_fit(x[:, None], y)
    m = np.abs(x) < cut
    b_cut, r2_cut = ols_fit(x[m][:, None], y[m])
    return (b_all[1], r2_all, n), (b_cut[1], r2_cut, int(m.sum()))


def t_stat_slope(x, y):
    b, _ = ols_fit(x[:, None], y)
    r = y - b[0] - b[1] * x
    se = sqrt((r @ r) / (len(y) - 2) / np.sum((x - x.mean()) ** 2))
    return b[1] / se


def spurious(n, reps, seed):
    """两条独立的随机游走 X、Y。返回：水平回归的平均 R²、|t| > 2 的比例；差分回归的平均 R²、|t| > 2 的比例。"""
    lv_r2, lv_t, df_r2, df_t = [], [], [], []
    for r in range(reps):
        z = normals(seed + r, 2 * n).reshape(2, n)
        X, Y = np.cumsum(z[0]), np.cumsum(z[1])
        lv_r2.append(ols_fit(X[:, None], Y)[1]); lv_t.append(abs(t_stat_slope(X, Y)) > 2)
        dx, dy = np.diff(X), np.diff(Y)
        df_r2.append(ols_fit(dx[:, None], dy)[1]); df_t.append(abs(t_stat_slope(dx, dy)) > 2)
    return float(np.mean(lv_r2)), float(np.mean(lv_t)), float(np.mean(df_r2)), float(np.mean(df_t))


def timing_sharpe(rho, n, seed):
    """日收益 r = rho·f + sqrt(1 − rho²)·噪声（f 是标准化的预测，R² = rho²）。每天持仓 f，返回年化夏普（模拟和理论）。"""
    z = normals(seed, 2 * n).reshape(2, n)
    f = z[0]
    r = rho * f + sqrt(1 - rho * rho) * z[1]
    pnl = f * r
    sim = pnl.mean() / pnl.std() * sqrt(252)
    theory = rho / sqrt(1 + rho * rho) * sqrt(252)      # E[f r] = rho, Var[f r] = 1 + rho²
    return float(sim), float(theory)


def outlier_effect(n, seed):
    """x、y 无关；再加一个离群点 (10, 10)。返回加之前和加之后的 R²。"""
    z = normals(seed, 2 * n).reshape(2, n)
    x, y = z[0], z[1]
    _, r0 = ols_fit(x[:, None], y)
    _, r1 = ols_fit(np.append(x, 10.0)[:, None], np.append(y, 10.0))
    return float(r0), float(r1)


def null_r2(n, k, reps, seed):
    """y 和 k 个自变量全是独立的噪声：样本内 R² 的平均（理论值 k/(n-1)）。"""
    out = 0.0
    for r in range(reps):
        z = normals(seed + r, n * (k + 1)).reshape(n, k + 1)
        out += ols_fit(z[:, :k], z[:, k])[1]
    return out / reps


def best_of_noise(n_sig, n_days, reps, seed):
    """n_sig 个纯噪声信号，前一半日子挑 |t| 最大的那个，再看它在后一半日子的 t（按前一半的符号）。返回两者的平均。"""
    ins, oos = [], []
    half = n_days // 2
    for r in range(reps):
        z = normals(seed + r, n_days * (n_sig + 1)).reshape(n_days, n_sig + 1)
        ret, sig = z[:, n_sig], z[:, :n_sig]
        def tstats(a, b):
            pnl = a * b[:, None]                    # 每个信号每天的盈亏 = 信号 × 收益
            return pnl.mean(0) / pnl.std(0, ddof=1) * sqrt(len(b))
        t_in = tstats(sig[:half], ret[:half])
        j = int(np.argmax(np.abs(t_in)))
        t_out = tstats(sig[half:, j:j + 1], ret[half:])[0]
        ins.append(abs(t_in[j]))
        oos.append(np.sign(t_in[j]) * t_out)
    return float(np.mean(ins)), float(np.mean(oos))


def spurious_share(n, reps, seed):
    """两条独立随机游走做水平回归，|t| > 2 的比例。"""
    hit = 0
    for r in range(reps):
        z = normals(seed + r, 2 * n).reshape(2, n)
        hit += abs(t_stat_slope(np.cumsum(z[0]), np.cumsum(z[1]))) > 2
    return hit / reps


if __name__ == "__main__":
    for k in (0, 10, 50):
        print("噪声变量", k, ":", noise_regressors(100, k, 200, 1).round(3))
    print("范围限制:", range_restriction(2000, 2))
    print("伪回归:", spurious(500, 300, 3))
    print("R² 1% 的择时夏普:", timing_sharpe(0.1, 252 * 40, 4))
    print("离群点:", outlier_effect(50, 5))
