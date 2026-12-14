"""拓展：分辨"高手"需要多少帖子；同时试很多信号时的假阳性。"""
import numpy as np
from scipy.stats import norm, spearmanr


def theory_hit(k, edge=0.004 / 0.02, weighted=True):
    """模拟里一个用户的方向和第二天收益同号的概率（忽略机器人日）。
    信息 x ~ N(0,1)；看多的概率 1/(1+e^{-kx})；第二天收益为正的概率 Φ(edge·x)。
    weighted=True：发帖数按 1 + 0.5|x| 加权（模拟里有信息的日子讨论更多）。"""
    x = np.linspace(-8, 8, 20001)
    w = norm.pdf(x) * ((1 + 0.5 * np.abs(x)) if weighted else 1.0)
    sb = 1 / (1 + np.exp(-k * x)); pr = norm.cdf(edge * x)
    return float(((sb * pr + (1 - sb) * (1 - pr)) * w).sum() / w.sum())


def posts_needed(gap, z=2.0):
    """命中率的标准误约 0.5/√n；要让差距 gap 超过 z 个标准误，n 至少 (z·0.5/gap)²。"""
    return (z * 0.5 / gap) ** 2


def random_signal_tstats(ret, n_signals=20, start=20, seed=12345):
    """和收益完全无关的随机信号，每天算 rank IC，返回每个信号平均 IC 的 t 值。"""
    rng = np.random.default_rng(seed)
    T, N = ret.shape
    out = []
    for _ in range(n_signals):
        S = rng.normal(size=(T, N))
        ics = np.array([spearmanr(S[d], ret[d + 1])[0] for d in range(start, T - 1)])
        out.append(ics.mean() / ics.std(ddof=1) * np.sqrt(len(ics)))
    return np.array(out)
