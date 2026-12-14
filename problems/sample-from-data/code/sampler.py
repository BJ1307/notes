"""第 75 题：给你一组数，怎么设计一个算法，按这组数的分布随机生成新的值。

  bootstrap        有放回地随机抽一个已有的数：只会生成见过的值
  inverse_interp   把数据排序当成分位数表，u ~ U(0,1) 在相邻两个数之间线性插值：生成数据范围内的连续值
  kde              先 bootstrap 抽一个，再加一点正态噪声（核密度估计），带宽用 Silverman 规则
  alias_build / alias_sample
                   数据是"值 + 权重"（或者有大量重复值）时，Vose 的别名法：O(n) 建表，每次抽样 O(1)
  block_bootstrap  时间序列：一次抽一整段连续的数据，保留自相关
  reservoir        数据是一条很长的流、放不进内存：蓄水池抽样，只存 k 个
随机数用 splitmix64，和 C++ 版本逐位相同（别名法和插值法的抽样结果完全一样）。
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


def uniforms01(seed, n):
    """[0, 1) 上的均匀数：取 53 位。"""
    return (splitmix64(seed, n) >> np.uint64(11)).astype(np.float64) * TWO53


def normals(seed, n):
    o = splitmix64(seed, 2 * n)
    u1 = ((o[0::2] >> np.uint64(11)).astype(np.float64) + 1.0) * TWO53
    u2 = (o[1::2] >> np.uint64(11)).astype(np.float64) * TWO53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def bootstrap(data, m, seed):
    data = np.asarray(data, float)
    idx = np.floor(uniforms01(seed, m) * len(data)).astype(int)   # 每个下标等概率
    return data[idx]


def inverse_interp(data, m, seed):
    """排好序的 n 个数 x_(0) ≤ … ≤ x_(n−1)，把它们放在分位数 0, 1/(n−1), …, 1 的位置上，中间线性插值。"""
    xs = np.sort(np.asarray(data, float))
    n = len(xs)
    pos = uniforms01(seed, m) * (n - 1)          # 在 [0, n−1) 上的位置
    i = np.floor(pos).astype(int)
    frac = pos - i
    return xs[i] + frac * (xs[i + 1] - xs[i])


def silverman_bandwidth(data):
    """h = 0.9 · min(标准差, 四分位距 / 1.34) · n^(−1/5)：数据接近正态时让密度估计的误差最小的经验公式。"""
    data = np.asarray(data, float)
    q75, q25 = np.percentile(data, [75, 25])
    return 0.9 * min(data.std(ddof=1), (q75 - q25) / 1.34) * len(data) ** (-0.2)


def kde(data, m, seed, h=None):
    h = silverman_bandwidth(data) if h is None else h
    return bootstrap(data, m, seed) + h * normals(seed + 1, m)


def alias_build(weights):
    """Vose 的别名法。把 n 个概率乘以 n，得到平均为 1 的高度；高度 < 1 的"矮柱"用一个 > 1 的"高柱"补满到 1。
    每个格子 i 记两个数：prob[i]（留给自己的比例）和 alias[i]（剩下的部分属于谁）。"""
    w = np.asarray(weights, float)
    n = len(w)
    scaled = w / w.sum() * n
    prob, alias = np.zeros(n), np.zeros(n, dtype=int)
    small = [i for i in range(n) if scaled[i] < 1.0]
    large = [i for i in range(n) if scaled[i] >= 1.0]
    while small and large:
        s, l = small.pop(), large.pop()
        prob[s], alias[s] = scaled[s], l           # 格子 s：自己占 scaled[s]，其余给 l
        scaled[l] -= 1.0 - scaled[s]               # l 拿出一部分去补 s
        (small if scaled[l] < 1.0 else large).append(l)
    for i in large + small:                        # 剩下的（浮点误差）都是满格
        prob[i] = 1.0
    return prob, alias


def alias_sample(prob, alias, m, seed):
    """每次：均匀地挑一个格子 i，再扔一次硬币，以 prob[i] 的概率取 i，否则取 alias[i]。O(1)。"""
    u = uniforms01(seed, 2 * m)
    n = len(prob)
    i = np.floor(u[0::2] * n).astype(int)
    return np.where(u[1::2] < prob[i], i, alias[i])


def block_bootstrap(series, m, block, seed):
    """移动分块自助：随机挑起点，抄一整段长度为 block 的连续数据，拼到长度 m。"""
    x = np.asarray(series, float)
    k = int(np.ceil(m / block))
    starts = np.floor(uniforms01(seed, k) * (len(x) - block + 1)).astype(int)
    return np.concatenate([x[s:s + block] for s in starts])[:m]


def reservoir(stream, k, seed):
    """蓄水池抽样：前 k 个先放进去；第 t 个（从 0 数，t ≥ k）以 k/(t+1) 的概率替换池子里随机一个。
    结束时池子里的 k 个是整条流的等概率样本。"""
    import random
    r = random.Random(seed)
    pool = []
    for t, x in enumerate(stream):
        if t < k:
            pool.append(x)
        else:
            j = r.randint(0, t)                    # 0..t 里均匀
            if j < k:
                pool[j] = x
    return pool


def pareto_tails(data, m, seed, frac=0.05):
    """中间用插值的经验分布，两端各 frac 比例换成帕累托尾巴（Hill 估计尾部指数），可以生成比历史更极端的值。"""
    xs = np.sort(np.asarray(data, float))
    n = len(xs)
    k = max(int(frac * n), 5)
    hi, lo = xs[n - k - 1], xs[k]                 # 两端的门槛（要求 hi > 0 > lo）
    a_hi = 1.0 / np.mean(np.log(xs[n - k:] / hi))  # Hill 估计：门槛以上的数取对数比的平均，再取倒数
    a_lo = 1.0 / np.mean(np.log(xs[:k] / lo))
    u = uniforms01(seed, m)
    p = k / n
    out = np.empty(m)
    up, dn = u > 1 - p, u < p
    mid = ~(up | dn)
    out[up] = hi * ((1 - u[up]) / p) ** (-1.0 / a_hi)      # 帕累托：P(X > x) = p·(x/hi)^(-α)
    out[dn] = lo * (u[dn] / p) ** (-1.0 / a_lo)
    pos = (u[mid] - p) / (1 - 2 * p) * (n - 2 * k - 2) + k   # 中间部分在 lo 和 hi 之间插值
    i = np.floor(pos).astype(int)
    out[mid] = xs[i] + (pos - i) * (xs[i + 1] - xs[i])
    return out, a_hi, a_lo


def cv_bandwidth(data, grid):
    """留一交叉验证选核密度带宽：对每个 h，算“去掉自己以后，别的点给自己的密度”的对数之和，取最大的 h。"""
    x = np.asarray(data, float)
    d = x[:, None] - x[None, :]
    best = None
    for h in grid:
        K = np.exp(-0.5 * (d / h) ** 2) / (h * np.sqrt(2 * np.pi))
        np.fill_diagonal(K, 0.0)
        ll = np.sum(np.log(K.sum(1) / (len(x) - 1) + 1e-300))
        if best is None or ll > best[1]:
            best = (h, ll)
    return best[0]


def ks_distance(a, b):
    """两组数的经验分布函数之间的最大距离（Kolmogorov–Smirnov 统计量）。"""
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    fa = np.searchsorted(a, grid, side="right") / len(a)
    fb = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(fa - fb)))


def acf1(x):
    x = np.asarray(x, float) - np.mean(x)
    return float(x[:-1] @ x[1:] / (x @ x))


if __name__ == "__main__":
    data = [1.0, 2.0, 2.0, 5.0]
    print("bootstrap:", bootstrap(data, 8, 1))
    print("插值:", inverse_interp(data, 5, 2).round(3))
    p, a = alias_build([0.5, 0.3, 0.15, 0.05])
    s = alias_sample(p, a, 100000, 3)
    print("别名法频率:", np.bincount(s, minlength=4) / len(s))
