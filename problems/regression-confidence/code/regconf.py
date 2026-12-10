"""第 45 题：用什么指标描述对回归的 confidence；样本越多越好吗；多少才够。

一元回归 y = a + b·x + e。几个模拟（随机数用 splitmix64 + Box–Muller，和 C++ 版本逐位相同）：
  demo        R² 很小但 t 很大，和 R² 很大但 t 很小
  overlap     重叠的多日收益：普通标准误低估，Newey–West 修正
  power       要检测相关系数 r，需要多少样本（公式 + 模拟核对）
  learning    p 个特征时，样本外 R² 随 n 的变化：n 要远大于 p / R²
  window      系数在缓慢变化时，窗口太长有偏差、太短有噪声，存在最优窗口
"""
from math import atanh, erf, sqrt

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


def phi(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


# ---------- 一元 OLS 和三种标准误 ----------

def ols1(x, y, nw_lag=0):
    """y = a + b·x + e 的最小二乘。返回字典：b、a、R²、普通标准误、White 稳健标准误、Newey–West 标准误、t、95% 区间。

    b = Σ(x−x̄)(y−ȳ) / Σ(x−x̄)²
    普通标准误：√(σ̂² / Σ(x−x̄)²)，σ̂² = 残差平方和 / (n − 2)
    White（HC0）：√(Σ (x_i−x̄)² ê_i²) / Σ(x−x̄)²            允许每个点的误差方差不同
    Newey–West：在 White 的基础上加上相邻 1..L 个点的协方差，权重 1 − ℓ/(L+1)
    """
    n = len(x)
    xc = x - x.mean()
    sxx = float(xc @ xc)
    b = float(xc @ (y - y.mean())) / sxx
    a = float(y.mean() - b * x.mean())
    e = y - a - b * x
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(e @ e) / sst
    se = sqrt(float(e @ e) / (n - 2) / sxx)
    u = xc * e                                   # 每个点对"斜率估计"的贡献
    s = float(u @ u)
    for ell in range(1, nw_lag + 1):
        s += 2 * (1 - ell / (nw_lag + 1)) * float(u[ell:] @ u[:-ell])
    se_hac = sqrt(s) / sxx
    se_white = sqrt(float(u @ u)) / sxx
    return dict(b=b, a=a, r2=r2, se=se, se_white=se_white, se_nw=se_hac, t=b / se, t_nw=b / se_hac,
                ci=(b - 1.96 * se, b + 1.96 * se), n=n)


def t_from_r(r, n):
    """一元回归里 t 和样本相关系数 r 的关系：t = r·√(n−2) / √(1−r²)。"""
    return r * sqrt(n - 2) / sqrt(1 - r * r)


# ---------- 模拟 1：R² 和 t 讲的是两件事 ----------

def demo(seed, n, beta):
    z = normals(seed, 2 * n).reshape(n, 2)       # 每个点先抽 x 再抽 e
    x, e = z[:, 0], z[:, 1]
    return ols1(x, beta * x + e)


# ---------- 模拟 2：重叠收益 ----------

def overlap_sim(n=2000, h=20, beta=0.05, rho=0.95, sims=300, seed=100):
    """信号 x 是持续性很强的 AR(1)（自相关 ρ）；日收益 r[t+1] = β·x[t] + e[t+1]。
    因变量用未来 h 天的累计收益：相邻两天的窗口重叠 h−1 天，残差高度自相关，x 也高度自相关。

    返回 (斜率估计的真实标准差（模拟）, 普通标准误的平均, Newey–West 标准误的平均（滞后 h−1）,
          普通 t 的平均, NW t 的平均, |普通 t| > 1.96 的比例（β = 0 时）, |NW t| > 1.96 的比例（β = 0 时）)。
    后两项另外在 β = 0（没有任何预测力）的情况下统计"误报率"，理想值是 5%。
    """
    out = []
    for b_true in (beta, 0.0):
        bs, se, senw, t, tnw = [], [], [], [], []
        for s in range(sims):
            z = normals(seed + s, 2 * (n + h)).reshape(n + h, 2)
            u, e = z[:, 0], z[:, 1]
            x = np.empty(n + h)
            x[0] = u[0]
            a = sqrt(1 - rho * rho)
            for k in range(1, n + h):
                x[k] = rho * x[k - 1] + a * u[k]          # 方差恒为 1 的 AR(1)
            r = np.zeros(n + h)
            r[1:] = b_true * x[:-1] + e[1:]
            c = np.concatenate([[0.0], np.cumsum(r)])
            y = c[1 + h: n + 1 + h] - c[1: n + 1]         # y[t] = r[t+1] + … + r[t+h]
            o = ols1(x[:n], y, nw_lag=h - 1)
            bs.append(o["b"]); se.append(o["se"]); senw.append(o["se_nw"]); t.append(o["t"]); tnw.append(o["t_nw"])
        out.append((bs, se, senw, t, tnw))
    bs, se, senw, t, tnw = out[0]
    _, _, _, t0, tnw0 = out[1]
    return (float(np.std(bs, ddof=1)), float(np.mean(se)), float(np.mean(senw)), float(np.mean(t)), float(np.mean(tnw)),
            float(np.mean(np.abs(t0) > 1.959963984540054)), float(np.mean(np.abs(tnw0) > 1.959963984540054)))


# ---------- 模拟 3：检验力 ----------

def n_needed(r, alpha_z=1.959963984540054, power_z=0.8416212335729143):
    """双侧 5%、检验力 80% 时，检测相关系数 r 需要的样本量（Fisher z 变换）：n = ((z_{α/2} + z_β)/atanh r)² + 3。"""
    return ((alpha_z + power_z) / atanh(r)) ** 2 + 3


def power_sim(r, n, sims=2000, seed=300):
    """真实相关系数为 r、样本量 n 时，|t| > 1.96 的比例。"""
    b = r / sqrt(1 - r * r)                      # 让 corr(x, y) = r：y = b·x + e
    hit = 0
    for s in range(sims):
        z = normals(seed + s, 2 * n).reshape(n, 2)
        o = ols1(z[:, 0], b * z[:, 0] + z[:, 1])
        hit += abs(o["t"]) > 1.959963984540054
    return hit / sims


# ---------- 模拟 4：学习曲线 ----------

def learning_curve(p=10, r2=0.01, ns=(50, 100, 300, 1000, 3000, 10000), sims=200, seed=500):
    """p 个独立标准正态特征，只有第一个有用，真实 R² = r2。没有截距。

    样本外均方误差可以直接算：E[(y − x'β̂)²] = 1 + ‖β̂ − β‖²（特征协方差是单位阵）。
    返回 [(n, 平均样本内 R², 平均样本外 R², 公式 r2 − (1−r2)·p/(n−p−1))]。
    """
    b1 = sqrt(r2 / (1 - r2))
    vy = 1 + b1 * b1
    beta = np.zeros(p); beta[0] = b1
    rows = []
    for n in ns:
        ins, oos = 0.0, 0.0
        for s in range(sims):
            z = normals(seed + 1000 * n + s, n * (p + 1)).reshape(n, p + 1)
            X, e = z[:, :p], z[:, p]
            y = X @ beta + e
            bh = np.linalg.solve(X.T @ X, X.T @ y)
            res = y - X @ bh
            ins += 1 - float(res @ res) / float(y @ y)
            oos += 1 - (1 + float((bh - beta) @ (bh - beta))) / vy
        rows.append((n, ins / sims, oos / sims, r2 - (1 - r2) * p / (n - p - 1)))
    return rows


# ---------- 模拟 5：系数在变时的最优窗口 ----------

def window_sim(Ls=(50, 100, 200, 400, 866, 1500, 3000, 6000), T=20000, q=0.002, sims=20, seed=700):
    """β_t 是随机游走（每天变化的标准差 q）；y_t = β_t·x_t + e_t。用最近 L 天做无截距回归估计"今天的 β"。

    返回 [(L, 平均平方误差（模拟）, 近似公式 1/L + q²L/3)]。最优 L* ≈ √3 / q。
    """
    Lmax = max(Ls)
    err = {L: 0.0 for L in Ls}
    cnt = 0
    for s in range(sims):
        z = normals(seed + s, 3 * T).reshape(T, 3)
        x, e, step = z[:, 0], z[:, 1], z[:, 2]
        b = 0.1 + np.cumsum(q * step)
        y = b * x + e
        cxy = np.concatenate([[0.0], np.cumsum(x * y)])
        cxx = np.concatenate([[0.0], np.cumsum(x * x)])
        ts = np.arange(Lmax, T)                   # 在第 t 天收盘，用 [t−L, t) 估计，和 b[t−1]（最新的真实值）比
        for L in Ls:
            bh = (cxy[ts] - cxy[ts - L]) / (cxx[ts] - cxx[ts - L])
            err[L] += float(((bh - b[ts - 1]) ** 2).sum())
        cnt += len(ts)
    return [(L, err[L] / cnt, 1 / L + q * q * L / 3) for L in Ls]


if __name__ == "__main__":
    for seed, n, beta in [(11, 5000, 0.07), (12, 20, 0.6)]:
        o = demo(seed, n, beta)
        print(n, beta, round(o["r2"], 4), round(o["t"], 2), o["ci"])
    print(overlap_sim(sims=50))
    print(n_needed(0.1), power_sim(0.1, 783, sims=500))
    print(learning_curve(sims=40))
    print(window_sim(sims=5))
