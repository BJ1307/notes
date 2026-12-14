"""第 43 题：回测赚钱、实盘不赚钱。一个可以逐项"打开问题"的玩具回测引擎。随机数用 splitmix64 + Box–Muller 自己生成，结果可复现。

模型（按天）：
  N 只股票。每只股票有一个信号 f，按 AR(1) 变化：f[t] = ρ·f[t−1] + √(1−ρ²)·u[t]，u 是标准正态。
  第 t 天的收益：r[t] = σ·(β·f[t−1] + e[t])，e 是标准正态。也就是说，昨天收盘时的信号能预测今天的收益。
  仓位：每只股票持有 w = 信号 / N（美元中性的多空组合，总仓位约为本金的 0.8 倍）。

五种情形，每一种比上一种多打开一个问题：
  0 回测原样：信号里混进了一点"明天的收益"（前视偏差，强度 κ），没有延迟，没有成本
  1 修掉前视偏差
  2 加上执行延迟：实盘晚一天才按信号调仓
  3 加上点差和手续费：每换手 1 元本金付 c
  4 加上市场冲击：每只股票冲击成本 ∝ 成交额^1.5（平方根律），规模越大越贵
"""
from dataclasses import dataclass
from math import erf, sqrt

import numpy as np

GOLDEN = np.uint64(0x9E3779B97F4A7C15)       # splitmix64 的步长（黄金比例 × 2^64）
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)
TWO53 = 2.0 ** -53


def splitmix64(seed, n):
    """splitmix64 的前 n 个输出。第 i 个输出只依赖 seed + (i+1)·GOLDEN，所以可以一次性用数组算。

    numpy 的 uint64 乘法溢出时按 2^64 取模（和 C++ 的无符号整数一样），正是 splitmix64 要的。
    """
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        return z ^ (z >> np.uint64(31))


def normals(seed, n):
    """Box–Muller：每两个均匀数变一个标准正态。u1 取 (0, 1]（避免 log 0），u2 取 [0, 1)。"""
    o = splitmix64(seed, 2 * n)
    u1 = ((o[0::2] >> np.uint64(11)).astype(np.float64) + 1.0) * TWO53
    u2 = (o[1::2] >> np.uint64(11)).astype(np.float64) * TWO53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


@dataclass
class Params:
    N: int = 50              # 股票数
    T: int = 5040            # 天数（20 年，让"长期"的数字稳定）
    rho: float = 0.6         # 信号的日自相关：越小，信号衰减越快
    beta: float = 0.018      # 信号对次日收益的预测强度（以日波动为单位）
    sigma: float = 0.01      # 日波动 1%
    kappa: float = 0.009     # 前视偏差的强度：信号里混进了 κ·(明天收益的噪声部分)
    fee: float = 0.0001      # 点差 + 手续费：每换手 1 元付 1 个基点
    impact: float = 0.5      # 平方根律的系数 Y
    q: float = 0.03          # 实盘规模：本金 / 每只股票的日成交额（只用于情形 4）
    seed: int = 20261210


def market(p: Params):
    """生成信号 f[t, a] 和收益 r[t, a]（t = 0..T）。随机数的顺序：第 t 天第 a 只股票用第 2(tN+a) 和 2(tN+a)+1 个正态数。"""
    z = normals(p.seed, (p.T + 1) * p.N * 2).reshape(p.T + 1, p.N, 2)
    u, e = z[:, :, 0], z[:, :, 1]
    f = np.empty_like(u)
    f[0] = u[0]
    s = sqrt(1 - p.rho ** 2)
    for t in range(1, p.T + 1):
        f[t] = p.rho * f[t - 1] + s * u[t]
    r = np.zeros_like(u)
    r[1:] = p.sigma * (p.beta * f[:-1] + e[1:])       # r[t] 由 f[t−1] 预测
    return f, r, e


def positions(f, e, p: Params, leak=False, delay=0):
    """第 t 天收盘时决定、在第 t+1 天持有的仓位 w[t]。

    leak=True：信号里混进 κ·e[t+1]（明天才知道的东西）。delay=d：用 d 天前的信号。
    """
    g = f.copy()
    if leak:
        g[:-1] = g[:-1] + p.kappa * e[1:]
    w = np.zeros_like(g)
    w[delay:] = g[: g.shape[0] - delay] / p.N
    return w


def pnl_series(w, r, p: Params, fee=0.0, impact_q=0.0):
    """每天的收益率（占本金）：持仓收益 − 换手成本 − 冲击成本。返回 (净收益, 持仓收益, 费用, 冲击, 换手)。"""
    gross = (w[:-1] * r[1:]).sum(axis=1)                      # 第 t+1 天：w[t]·r[t+1]
    dw = np.abs(np.diff(w, axis=0, prepend=0.0))[:-1]          # 第 t 天收盘的调仓量 |w[t] − w[t−1]|
    turnover = dw.sum(axis=1)
    fees = fee * turnover
    # 平方根律：每只股票成交额 = 本金·|Δw|，单位成交额的冲击 = Y·σ·√(成交额/日成交额) = Y·σ·√(q·|Δw|)
    imp = p.impact * p.sigma * np.sqrt(impact_q) * (dw ** 1.5).sum(axis=1)
    return gross - fees - imp, gross, fees, imp, turnover


def sharpe(x):
    """年化夏普：日均值 / 日标准差 × √252。"""
    return float(x.mean() / x.std(ddof=1) * sqrt(252))


CASES = ["0 回测原样", "1 去掉前视偏差", "2 加上执行延迟 1 天", "3 加上点差和手续费", "4 加上市场冲击（实盘规模）"]


def waterfall(p: Params = Params()):
    """五种情形的年化收益、年化波动、夏普、日均换手。返回 [(名字, 年化收益, 年化波动, 夏普, 换手), ...]。"""
    f, r, e = market(p)
    settings = [dict(leak=True, delay=0, fee=0.0, q=0.0), dict(leak=False, delay=0, fee=0.0, q=0.0),
                dict(leak=False, delay=1, fee=0.0, q=0.0), dict(leak=False, delay=1, fee=p.fee, q=0.0),
                dict(leak=False, delay=1, fee=p.fee, q=p.q)]
    out = []
    for name, s in zip(CASES, settings):
        w = positions(f, e, p, leak=s["leak"], delay=s["delay"])
        net, gross, fees, imp, to = pnl_series(w, r, p, s["fee"], s["q"])
        out.append((name, float(net.mean() * 252), float(net.std(ddof=1) * sqrt(252)), sharpe(net), float(to.mean())))
    return out


def capacity_curve(p: Params = Params(), qs=(0.0, 0.001, 0.002, 0.004, 0.006, 0.01, 0.015, 0.02, 0.03, 0.05)):
    """实盘设置（延迟 + 手续费 + 冲击）下，规模 q 对应的年化收益率、夏普和"年化美元收益"。

    美元收益 = 收益率 × 本金，本金 ∝ q（日成交额固定），这里以 q 本身当作本金的单位。
    """
    f, r, e = market(p)
    w = positions(f, e, p, delay=1)
    rows = []
    for q in qs:
        net = pnl_series(w, r, p, p.fee, q)[0]
        rows.append((q, float(net.mean() * 252), sharpe(net), float(net.mean() * 252 * q)))
    return rows


# ---------- 排查：只用"实盘记录"能看到的东西，把问题一个一个找出来 ----------

def evidence(p: Params = Params()):
    """返回一个字典，每一项对应页面里的一步排查。"""
    f, r, e = market(p)
    out = {}
    # 第 1 步：同一天，回测重新算出来的信号 vs 实盘当时算出来的信号。差值和"下一天的收益"相关 = 前视偏差
    g = f.copy(); g[:-1] += p.kappa * e[1:]
    diff = (g - f)[:-1].ravel()
    nxt = r[1:].ravel()
    out["diff_max"] = float(np.abs(g - f).max())
    out["diff_corr_next"] = float(np.corrcoef(diff, nxt)[0, 1])
    # 第 2 步：信号对未来第 1、2、3、4 天收益的预测力（信息系数 IC）。衰减得越快，延迟越致命
    out["ic_by_lag"] = [float(np.corrcoef(f[: -k].ravel(), r[k:].ravel())[0, 1]) for k in (1, 2, 3, 4)]
    # 第 3 步：实盘每换手 1 元实际付了多少（费用 + 冲击），对比回测假设的 0
    w = positions(f, e, p, delay=1)
    net, gross, fees, imp, to = pnl_series(w, r, p, p.fee, p.q)
    out["cost_per_turnover_bps"] = float((fees + imp).sum() / to.sum() * 1e4)
    # 第 4 步：用成交记录估计冲击：每笔"单位成交额的冲击"对 √(成交额/日成交额) 回归，斜率 ≈ Y·σ
    dw = np.abs(np.diff(w, axis=0, prepend=0.0))[:-1].ravel()
    m = dw > 1e-6
    x = np.sqrt(p.q * dw[m])
    noise = normals(p.seed + 1, int(m.sum())) * 2e-4            # 单笔成本的测量噪声（2 个基点）
    y = p.impact * p.sigma * x + noise
    out["impact_slope"] = float((x * y).sum() / (x * x).sum())   # 过原点的最小二乘
    out["impact_true"] = p.impact * p.sigma
    return out


# ---------- 另外两个原因：过拟合（多重检验），以及"实盘时间太短，本来就看不出来" ----------

def best_of_many(M, years_is=5, years_oos=5, trials=200, seed=7):
    """M 个完全没有预测力的策略（月收益 iid 标准正态），挑样本内夏普最高的那个，看它样本外的夏普。

    用月收益（一年 12 个），每次试验单独生成随机数，省内存。
    返回 (样本内最高夏普的平均, 被挑中者样本外夏普的平均)。
    """
    m_is, m_oos = 12 * years_is, 12 * years_oos
    top, after = 0.0, 0.0
    for k in range(trials):
        z = normals(seed * 1_000_003 + M * 1009 + k, M * (m_is + m_oos)).reshape(M, m_is + m_oos)
        s_is = z[:, :m_is].mean(axis=1) / z[:, :m_is].std(axis=1, ddof=1) * sqrt(12)
        b = int(s_is.argmax())
        o = z[b, m_is:]
        top += float(s_is[b])
        after += float(o.mean() / o.std(ddof=1) * sqrt(12))
    return top / trials, after / trials


def phi(x):
    """标准正态分布函数。"""
    return 0.5 * (1 + erf(x / sqrt(2)))


def prob_losing(true_sr, years):
    """真实夏普为 true_sr 的策略，实盘 years 年里累计亏钱的概率 ≈ Φ(−SR·√years)。"""
    return phi(-true_sr * sqrt(years))


if __name__ == "__main__":
    for row in waterfall():
        print(f"{row[0]:<22} 年化收益 {row[1]:+.2%}  波动 {row[2]:.2%}  夏普 {row[3]:+.2f}  换手 {row[4]:.3f}")
    print(evidence())
