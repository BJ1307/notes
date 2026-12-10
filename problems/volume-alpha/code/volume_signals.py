"""第 21 题：用成交量构造 alpha 信号。

数据是模拟的面板（T 天 × N 只股票）。模拟时按文献故意放进三种机制，
用来演示每个信号怎么算、怎么检验；这里的数字不代表真实市场里效应的大小。
  1. 流动性冲击：有人因为非信息原因急着买卖，成交量放大、价格被推开，第二天回吐（Campbell, Grossman, Wang 1993）。
  2. 信息冲击：知情交易者带着信息交易，成交量放大、价格移动，第二天继续（Llorente, Michaely, Saar, Wang 2002）。
     小公司里信息交易的比例更高，大公司里流动性交易更多。
  3. 关注度冲击：成交量突然放大但价格没怎么动，之后几天缓慢上涨（Gervais, Kaniel, Mingelgrin 2001 的高成交量溢价）。

所有矩阵的形状都是 (T, N)：第 t 行是第 t 天，第 i 列是第 i 只股票。
"""
import numpy as np


def simulate_panel(n_stocks=500, n_days=750, seed=0):
    rng = np.random.default_rng(seed)                       # 固定种子，结果可复现
    N, T = n_stocks, n_days
    size = rng.normal(0.0, 1.0, N)                          # 标准化的公司规模（对数市值），均值 0、标准差 1
    informed = 1.0 / (1.0 + np.exp(1.5 * size))             # 信息交易的比例：规模越小越高，落在 0 到 1 之间
    base_lv = 13.0 + 1.2 * size + rng.normal(0.0, 0.3, N)   # 每只股票平常的对数成交量（股数）
    beta = rng.normal(1.0, 0.3, N)                          # 市场 beta
    mkt = rng.normal(0.0003, 0.01, T)                       # 市场每天的收益

    ret = np.zeros((T, N))                                  # 每天的收益
    lv = np.zeros((T, N))                                   # 每天的对数成交量
    carry = np.zeros((T + 6, N))                            # 冲击留给未来几天的收益（回吐、延续、慢慢上涨）
    noise = base_lv.copy()                                  # 成交量的慢变部分，AR(1)
    for t in range(T):
        noise = base_lv + 0.6 * (noise - base_lv) + rng.normal(0.0, 0.25, N)    # 成交量有记忆：今天高，明天也偏高
        r = beta * mkt[t] + rng.normal(0.0, 0.015, N) + carry[t]                # 市场部分 + 个股噪声 + 以前冲击留下的部分
        v = noise.copy()
        event = rng.random(N) < 0.08                                            # 8% 的股票-天有一笔大单冲击
        q = rng.normal(0.0, 2.0, N) * event                                     # 冲击的方向和大小（买为正）
        is_info = rng.random(N) < informed                                      # 这笔冲击是知情交易还是流动性交易
        r += 0.01 * q                                                           # 当天价格被推动
        carry[t + 1] += np.where(is_info, 0.3, -0.7) * 0.01 * q                 # 第二天：知情的延续 30%，流动性的回吐 70%
        v += event * (0.8 + 0.3 * np.abs(q))                                    # 有冲击时成交量放大
        attn = (rng.random(N) < 0.05) & ~event                                  # 5% 的股票-天有"关注度"冲击（且当天没有大单）
        v += attn * 1.0                                                         # 成交量放大，价格不动
        for k in range(1, 6):
            carry[t + k] += attn * 0.0015                                       # 之后 5 天每天多涨 0.15%
        ret[t], lv[t] = r, v
    price = 20.0 * np.exp(np.cumsum(ret, axis=0))                               # 收盘价：从 20 开始按收益累乘
    dollar_vol = np.exp(lv) * price                                             # 成交额 = 股数 × 价格
    return dict(ret=ret, lv=lv, price=price, dollar_vol=dollar_vol, size=size, informed=informed, mkt=mkt)


# ---------------- 信号：第 t 天收盘时只用 t 及以前的数据 ----------------

def abnormal_volume(lv, window=20):
    """异常成交量：今天的对数成交量，相对过去 window 天（不含今天）的均值，用过去的标准差标准化。"""
    T, N = lv.shape
    out = np.full((T, N), np.nan)                          # 前 window 天没有足够历史，记 nan
    for t in range(window, T):
        past = lv[t - window:t]                            # 第 t-window 到 t-1 天，共 window 行
        out[t] = (lv[t] - past.mean(0)) / past.std(0, ddof=1)
    return out


def amihud(ret, dollar_vol, window=20):
    """Amihud 非流动性：过去 window 天（含今天）|收益| / 成交额 的平均，乘 1e9 只为了数字好看；取对数让分布不那么偏。"""
    T, N = ret.shape
    x = np.abs(ret) / dollar_vol * 1e9
    out = np.full((T, N), np.nan)
    for t in range(window - 1, T):
        out[t] = np.log(x[t - window + 1:t + 1].mean(0))
    return out


def realized_vol(ret, window=20):
    """过去 window 天（不含今天）收益的标准差，用来判断今天的收益算不算"大"。"""
    T, N = ret.shape
    out = np.full((T, N), np.nan)
    for t in range(window, T):
        out[t] = ret[t - window:t].std(0, ddof=1)
    return out


def hvp_signal(av, ret, vol, quiet=1.0):
    """高成交量溢价：成交量异常放大、但价格没怎么动（|今天收益| < quiet 个标准差）的才算；否则记 0。"""
    calm = np.abs(ret) < quiet * vol                       # nan 比较的结果是 False，所以没有历史的地方也是 0
    return np.where(calm, np.nan_to_num(av), 0.0)


def volume_reversal(av, ret):
    """放量反转：今天放量的价格变动，明天倾向于回吐（大公司更明显）。信号 = -今天收益 × max(异常成交量, 0)。"""
    return -ret * np.maximum(np.nan_to_num(av), 0.0)


# ---------------- 检验 ----------------

def rank(x):
    """把一行数换成名次（0 到 n-1），相同的数给平均名次。nan 不参与，名次也是 nan。"""
    out = np.full(x.shape, np.nan)
    ok = ~np.isnan(x)
    v = x[ok]
    order = np.argsort(v, kind="mergesort")                # 稳定排序：相同的数保持原来的先后
    r = np.empty(len(v))
    r[order] = np.arange(len(v))
    # 相同的数取平均名次
    sv = v[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    out[ok] = r
    return out


def rank_ic(signal, fwd):
    """每天的截面 Spearman 相关：信号的名次和未来收益的名次的相关系数。返回长度 T 的数组。"""
    T = signal.shape[0]
    ics = np.full(T, np.nan)
    for t in range(T):
        ok = ~np.isnan(signal[t]) & ~np.isnan(fwd[t])
        if ok.sum() < 10 or np.all(signal[t][ok] == signal[t][ok][0]):
            continue                                        # 样本太少或信号全一样，相关系数没有意义
        a, b = rank(signal[t][ok]), rank(fwd[t][ok])
        ics[t] = np.corrcoef(a, b)[0, 1]
    return ics


def forward_return(ret, h=1):
    """第 t 天收盘之后 h 天的累计收益：第 t+1 到 t+h 天的收益相加（对数近似）。最后 h 天没有，记 nan。"""
    T, N = ret.shape
    out = np.full((T, N), np.nan)
    c = np.vstack([np.zeros((1, N)), np.cumsum(ret, axis=0)])   # c[k] = 前 k 天收益之和
    for t in range(T - h):
        out[t] = c[t + 1 + h] - c[t + 1]
    return out


def quintile_spread(signal, fwd):
    """每天按信号分成 5 组，返回每组下一期的平均收益（T × 5），第 0 组信号最低。"""
    T = signal.shape[0]
    out = np.full((T, 5), np.nan)
    for t in range(T):
        ok = ~np.isnan(signal[t]) & ~np.isnan(fwd[t])
        if ok.sum() < 50:
            continue
        q = np.floor(rank(signal[t][ok]) / ok.sum() * 5).astype(int)    # 名次 / 个数 × 5 → 0..4
        f = fwd[t][ok]
        out[t] = [f[q == k].mean() for k in range(5)]
    return out
