"""第 337 题（citsec onsite，QR 一面的研究讨论）：股票高度相关时怎么学横截面关系；数据很吵怎么办。

模拟市场：N 只股票、T 天。收益 = 市场因子 + K 个行业/风格因子 + 特质收益（厚尾）。
另有一个“信号” s_{i,t}，只能预测下一天的特质收益，而且很弱（IC 约 0.03）。全部是模拟数据。
"""
import numpy as np


def market(N=400, T=1000, K=10, ic=0.03, df=4, seed=0):
    rng = np.random.default_rng(seed)
    beta = rng.normal(1.0, 0.25, N)                       # 市场贝塔
    B = rng.normal(0, 1, (N, K)) * 0.6                    # 其他因子的暴露
    mkt = rng.standard_normal(T) * 1.0
    F = rng.standard_normal((T, K)) * 0.35
    idio = rng.standard_t(df, (T, N)) / np.sqrt(df / (df - 2)) * 1.15   # 厚尾的特质收益，方差约 1.3
    S = rng.standard_normal((T, N))                       # 信号：t 日收盘后已知
    R = np.outer(mkt, beta) + F @ B.T + idio
    R[1:] += ic * 1.15 * S[:-1]                           # 信号只预测下一天的特质部分
    return dict(R=R, S=S, beta=beta, B=B, mkt=mkt, F=F, K=K)


def corr_with_market(R, mkt):
    Rc = R - R.mean(0); m = mkt - mkt.mean()
    return (Rc.T @ m) / np.sqrt((Rc**2).sum(0) * (m @ m))


def eigen_spectrum(R):
    """收益的相关矩阵的特征值（从大到小）和 Marchenko–Pastur 噪声上界 (1 + √(N/T))²。"""
    Z = (R - R.mean(0)) / R.std(0)
    T, N = Z.shape
    ev = np.linalg.eigvalsh(Z.T @ Z / T)[::-1]
    return ev, (1 + np.sqrt(N / T)) ** 2


def residualize(R, train, k):
    """在训练段上用 PCA 估计前 k 个因子的载荷 V，在全部日子上去掉这些方向：R − R V Vᵀ。"""
    Z = R[train] - R[train].mean(0)
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    V = Vt[:k].T
    return R - R @ V @ V.T


def daily_ic(S, R):
    """每天的横截面相关：corr(s_{·,t}, r_{·,t+1})。返回每天的 IC。"""
    s = S[:-1] - S[:-1].mean(1, keepdims=True); r = R[1:] - R[1:].mean(1, keepdims=True)
    return (s * r).sum(1) / np.sqrt((s**2).sum(1) * (r**2).sum(1))


def rank_rows(A):
    """每一行（每一天）换成横截面的秩，再标准化。"""
    rk = np.argsort(np.argsort(A, axis=1), axis=1).astype(float)
    return (rk - rk.mean(1, keepdims=True)) / rk.std(1, keepdims=True)


def ic_table(M, test_start=500):
    """测试段上，信号和下一天收益的关系，四种算法：
    ① 所有“股票 × 天”混在一起的相关（原始收益，市场的涨跌都算进噪声）；
    ② 每天的横截面相关再取平均（等于每天先减去横截面均值）；
    ③ 目标先去掉 PCA 前 K + 1 个因子（在训练段上估载荷）；
    ④ 在 ③ 的基础上用秩代替数值（对厚尾稳健）。
    返回 (平均相关, 每天相关的标准差, t 值 = 均值/标准差 × √天数)；① 的 t 值不可信（同一天的残差相关）。"""
    R, S = M["R"], M["S"]
    s, r = S[test_start - 1:-1], R[test_start:]
    pooled = np.corrcoef(s.ravel(), r.ravel())[0, 1]
    res = residualize(R, np.arange(test_start), M["K"] + 1)[test_start:]
    out = {"① 混在一起（原始收益）": (pooled, np.nan, np.nan)}
    for name, (a, b) in (("② 每天横截面相关（原始收益）", (s, r)),
                         (f"③ 每天横截面相关（去掉 {M['K'] + 1} 个因子）", (s, res)),
                         ("④ 同 ③，用秩", (rank_rows(s), rank_rows(res)))):
        ac = a - a.mean(1, keepdims=True); bc = b - b.mean(1, keepdims=True)
        ic = (ac * bc).sum(1) / np.sqrt((ac**2).sum(1) * (bc**2).sum(1))
        out[name] = (ic.mean(), ic.std(), ic.mean() / ic.std() * np.sqrt(len(ic)))
    return out


def ledoit_wolf(X):
    """Ledoit–Wolf (2004)：样本协方差往 m·I 收缩，收缩强度从数据里估。X 是 T × N（已中心化）。"""
    T, N = X.shape
    S = X.T @ X / T
    m = np.trace(S) / N
    d2 = ((S - m * np.eye(N)) ** 2).sum() / N
    b2_bar = ((np.einsum("ti,ti->t", X, X) ** 2).sum() - T * (S**2).sum()) / T**2 / N
    b2 = min(b2_bar, d2)
    a = b2 / d2
    return a * m * np.eye(N) + (1 - a) * S, a


def factor_cov(X, k):
    """因子模型的协方差：前 k 个主成分 + 对角的特质方差。"""
    S = X.T @ X / len(X)
    w, V = np.linalg.eigh(S)
    w, V = w[::-1][:k], V[:, ::-1][:, :k]
    low = (V * w) @ V.T
    return low + np.diag(np.maximum(np.diag(S - low), 1e-6))


def minvar_oos(M, train_len=300, step=50):
    """滚动：用过去 train_len 天估协方差，算最小方差组合，持有接下来 step 天；返回各方法的样本外年化波动。"""
    R = M["R"]; T, N = R.shape
    res = {"等权": [], "样本协方差": [], "Ledoit–Wolf 收缩": [], f"因子模型（{M['K'] + 1} 个因子）": []}
    for t0 in range(train_len, T - step + 1, step):
        X = R[t0 - train_len:t0] - R[t0 - train_len:t0].mean(0)
        covs = {"样本协方差": X.T @ X / train_len, "Ledoit–Wolf 收缩": ledoit_wolf(X)[0],
                f"因子模型（{M['K'] + 1} 个因子）": factor_cov(X, M["K"] + 1)}
        fut = R[t0:t0 + step]
        res["等权"].append(fut @ (np.ones(N) / N))
        for k, C in covs.items():
            w = np.linalg.solve(C, np.ones(N)); w /= w.sum()
            res[k].append(fut @ w)
    return {k: np.concatenate(v).std() * np.sqrt(252) for k, v in res.items()}


def huber_fit(x, y, c=1.345, iters=50):
    """一元 Huber 回归（过原点）：迭代加权最小二乘，残差超过 c 倍尺度的点权重降为 c/|残差|。"""
    b = (x @ y) / (x @ x)
    for _ in range(iters):
        r = y - b * x
        s = np.median(np.abs(r - np.median(r))) / 0.6745
        u = np.abs(r) / (c * s)
        w = np.where(u <= 1, 1.0, 1.0 / u)
        b = (w * x) @ y / ((w * x) @ x)
    return b


def robust_efficiency(n=500, b=0.05, df=3, trials=3000, seed=1, raw=False):
    """y = b x + 厚尾噪声（自由度 3 的 t 分布）：比较几种估计量。各估计量的尺度不同（秩相关不是斜率），
    所以用“平均 ÷ 标准差”（相当于平均的 t 值）比较哪个更容易把真实的弱信号认出来。"""
    rng = np.random.default_rng(seed)
    est = {"OLS": [], "y 截尾（3 倍 MAD）后 OLS": [], "Huber": [], "秩相关换算": []}
    for _ in range(trials):
        x = rng.standard_normal(n); y = b * x + rng.standard_t(df, n)
        est["OLS"].append((x @ y) / (x @ x))
        med = np.median(y); mad = np.median(np.abs(y - med)) / 0.6745
        yw = np.clip(y, med - 3 * mad, med + 3 * mad)
        est["y 截尾（3 倍 MAD）后 OLS"].append((x @ (yw - yw.mean())) / (x @ x))
        est["Huber"].append(huber_fit(x, y))
        rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
        rs = np.corrcoef(rx, ry)[0, 1]
        est["秩相关换算"].append(rs)
    if raw:
        return {k: np.array(v) for k, v in est.items()}
    return {k: (np.mean(v), np.std(v)) for k, v in est.items()}


def shuffled_max_eig(R, seed=0):
    """平行分析：把每只股票的时间顺序各自打乱（破坏股票之间的相关，保留各自的分布），再算相关矩阵的最大特征值。"""
    rng = np.random.default_rng(seed)
    Rs = np.column_stack([rng.permutation(R[:, i]) for i in range(R.shape[1])])
    return float(np.linalg.eigvalsh(np.corrcoef(Rs.T))[-1])


def two_stock_example(n=200_000, c=0.2, seed=2):
    """最小的例子：A = 0.6 m + 0.8 e_A，信号 s 和 e_A 的相关是 c。返回 corr(s, A) 和 corr(s, A − 0.6 m)。"""
    rng = np.random.default_rng(seed)
    m, eA, z = rng.standard_normal((3, n))
    s = c * eA + np.sqrt(1 - c * c) * z
    A = 0.6 * m + 0.8 * eA
    return np.corrcoef(s, A)[0, 1], np.corrcoef(s, A - 0.6 * m)[0, 1]


def normal_check(n=500, b=0.05, trials=2000, seed=5):
    """对照：噪声换成正态时，最小二乘和 Huber 的“平均 ÷ 标准差”。"""
    rng = np.random.default_rng(seed)
    ols, hub = [], []
    for _ in range(trials):
        x = rng.standard_normal(n); y = b * x + rng.standard_normal(n)
        ols.append((x @ y) / (x @ x)); hub.append(huber_fit(x, y))
    ols, hub = np.array(ols), np.array(hub)
    return ols.mean() / ols.std(), hub.mean() / hub.std()
