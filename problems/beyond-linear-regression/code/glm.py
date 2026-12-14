"""第 74 题：线性回归之外的回归模型，从零实现四个最常用的，并和 statsmodels / scikit-learn 对照。

  logistic   y ∈ {0, 1}（例如：挂单会不会成交、下一笔价格变动是涨是跌）
             P(y=1 | x) = 1 / (1 + e^{−xβ})，最大化对数似然；牛顿法（= 迭代重加权最小二乘 IRLS）
  poisson    y 是计数（例如：下一分钟有几笔成交）；E[y | x] = e^{xβ}，同样用牛顿法
  huber      y 连续但有厚尾 / 离群点：小残差用平方、大残差用绝对值；IRLS，权重 = min(1, c / |残差|)
  quantile   想要条件分位数而不是条件均值（例如风险价值）：最小化 Σ ρ_τ(残差)，ρ_τ(u) = u(τ − 1{u<0})；
             用平滑后的 IRLS 迭代
所有函数的 X 都已经包含一列 1（截距）。随机数用 splitmix64 + Box–Muller，和 C++ 版本相同。
"""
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


def uniforms(seed, n):
    return ((splitmix64(seed, n) >> np.uint64(11)).astype(np.float64) + 1.0) * TWO53   # (0, 1]


def normals(seed, n):
    o = splitmix64(seed, 2 * n)
    u1 = ((o[0::2] >> np.uint64(11)).astype(np.float64) + 1.0) * TWO53
    u2 = (o[1::2] >> np.uint64(11)).astype(np.float64) * TWO53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def logistic(X, y, iters=50):
    """牛顿法：梯度 Xᵀ(y − p)，海森矩阵 −XᵀWX，W = diag(p(1 − p))。每步解一个加权最小二乘。"""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = sigmoid(X @ b)
        W = p * (1 - p)
        step = np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-12:
            break
    return b


def poisson(X, y, iters=50, offset=None):
    """牛顿法：μ = e^{Xβ + offset}，梯度 Xᵀ(y − μ)，海森矩阵 −XᵀWX，W = diag(μ)。
    offset 是系数固定为 1 的一列（通常是 log(观测时长)），不给就是 0。"""
    off = np.zeros(len(y)) if offset is None else np.asarray(offset, dtype=float)
    b = np.zeros(X.shape[1])
    b[0] = np.log(max(y.mean(), 1e-9)) - off.mean()   # 从"只有截距"的解附近出发，更稳
    for _ in range(iters):
        mu = np.exp(X @ b + off)
        step = np.linalg.solve(X.T @ (X * mu[:, None]), X.T @ (y - mu))
        b += step
        if np.max(np.abs(step)) < 1e-12:
            break
    return b


def huber(X, y, c=1.345, iters=200):
    """Huber 回归（尺度用残差的 MAD 估计，和 statsmodels RLM 的默认做法一样）。
    损失 ρ(u) = u²/2（|u| ≤ c），c|u| − c²/2（|u| > c），u 是除以尺度后的残差。IRLS：权重 w = min(1, c/|u|)。"""
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(iters):
        r = y - X @ b
        s = np.median(np.abs(r - np.median(r))) / 0.6744897501960817   # MAD / Φ⁻¹(0.75)：正态时等于标准差
        u = np.abs(r / s)
        w = np.minimum(1.0, c / np.maximum(u, 1e-12))
        nb = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y))
        if np.max(np.abs(nb - b)) < 1e-10:
            b = nb
            break
        b = nb
    return b


def quantile(X, y, tau, iters=500, eps=1e-6):
    """分位数回归：最小化 Σ ρ_τ(y − Xβ)。ρ_τ(u) = τ·u（u ≥ 0），(τ − 1)·u（u < 0）。
    IRLS：把 |u| 换成 u²/|u|，权重 w = (τ 或 1 − τ) / max(|u|, eps)。"""
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(iters):
        r = y - X @ b
        w = np.where(r >= 0, tau, 1 - tau) / np.maximum(np.abs(r), eps)
        nb = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y))
        if np.max(np.abs(nb - b)) < 1e-9:
            b = nb
            break
        b = nb
    return b


def check_loss(r, tau):
    return float(np.sum(np.where(r >= 0, tau * r, (tau - 1) * r)))



def poisson_draw(lam, u):
    """逆分布函数法生成泊松数：从 k = 0 开始累加 P(Y = k)，直到累计概率不小于 u。"""
    y = np.zeros(len(lam))
    for i in range(len(lam)):
        k, p = 0, np.exp(-lam[i])
        F = p
        while u[i] > F and k < 5000:
            k += 1
            p *= lam[i] / k
            F += p
        y[i] = k
    return y


def overdispersion(n, reps, seed, shape=1.0):
    """计数 = 泊松(λ·G)，G ~ Gamma(shape, 1/shape)（均值 1、方差 1/shape），所以方差 = μ + μ²/shape，比泊松大。
    每次重新抽数据、做泊松回归。返回：斜率估计的实际标准差，以及三种平均标准误：泊松公式、乘以离散度的修正、稳健（三明治）公式。"""
    rng = np.random.default_rng(seed)
    est, se_p, se_q, se_r = [], [], [], []
    for _ in range(reps):
        x = rng.normal(size=n)
        X = np.column_stack([np.ones(n), x])
        lam = np.exp(1.0 + 0.8 * x) * rng.gamma(shape, 1.0 / shape, size=n)
        y = rng.poisson(lam).astype(float)
        b = poisson(X, y)
        mu = np.exp(X @ b)
        cov = np.linalg.inv(X.T @ (X * mu[:, None]))
        phi = np.sum((y - mu) ** 2 / mu) / (n - 2)       # 皮尔逊离散度：方差是均值的几倍
        meat = X.T @ (X * ((y - mu) ** 2)[:, None])       # 稳健（三明治）标准误的“夹心”
        rob = cov @ meat @ cov
        est.append(b[1]); se_p.append(np.sqrt(cov[1, 1])); se_q.append(np.sqrt(phi * cov[1, 1])); se_r.append(np.sqrt(rob[1, 1]))
    return float(np.std(est)), float(np.mean(se_p)), float(np.mean(se_q)), float(np.mean(se_r))


def exposure_demo(n, seed):
    """有的样本观测 1 分钟、有的 5 分钟，而且高波动时更常观测 5 分钟。真实每分钟强度 e^{1 + 0.8x}。
    返回：不加 offset 和加 offset 的系数。"""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    T = np.where(rng.random(n) < sigmoid(1.5 * x), 5.0, 1.0)
    y = rng.poisson(T * np.exp(1.0 + 0.8 * x)).astype(float)
    X = np.column_stack([np.ones(n), x])
    return poisson(X, y), poisson(X, y, offset=np.log(T))


def separable_path(iters=8):
    """完全可分的数据（x < 0 全是 0，x > 0 全是 1）：牛顿法每一轮的斜率和对数似然，斜率越走越大。"""
    x = np.array([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0])
    y = (x > 0).astype(float)
    X = np.column_stack([np.ones(len(x)), x])
    b, out = np.zeros(2), []
    for _ in range(iters):
        p = sigmoid(X @ b)
        W = np.maximum(p * (1 - p), 1e-300)
        b = b + np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (y - p))
        q = np.clip(sigmoid(X @ b), 1e-300, 1 - 1e-16)
        out.append((float(b[1]), float(np.sum(y * np.log(q) + (1 - y) * np.log(1 - q)))))
    return out

# ---------------- 用来演示的数据 ----------------
def data_fill(n, seed):
    """挂单会不会成交：x = 排队位置前面的量（标准化），越靠前越容易成交。真实 P = σ(0.5 − 1.5x)。"""
    x = normals(seed, n)
    y = (uniforms(seed + 1, n) < sigmoid(0.5 - 1.5 * x)).astype(float)
    return np.column_stack([np.ones(n), x]), y


def data_counts(n, seed):
    """一分钟的成交笔数：x = 标准化的波动率，E[y] = e^{1 + 0.8x}。
    泊松数用"逆分布函数"生成：一个均匀数 u，从 k = 0 开始累加 P(Y = k)，直到累计概率 ≥ u。"""
    x = normals(seed, n)
    lam = np.exp(1.0 + 0.8 * x)
    u = uniforms(seed + 1, n)
    y = np.zeros(n)
    for i in range(n):
        k, p = 0, np.exp(-lam[i])               # P(Y = 0)
        F = p
        while u[i] > F and k < 1000:
            k += 1
            p *= lam[i] / k                     # P(Y = k) = P(Y = k − 1)·λ/k
            F += p
        y[i] = k
    return np.column_stack([np.ones(n), x]), y


def data_heavy(n, seed, df=3):
    """y = 1 + 2x + t 分布噪声（自由度 3，厚尾），再把 2% 的点改成离群点。"""
    x = normals(seed, n)
    z = normals(seed + 1, n * (df + 1)).reshape(n, df + 1)
    t = z[:, 0] / np.sqrt((z[:, 1:] ** 2).sum(axis=1) / df)
    y = 1 + 2 * x + t
    k = max(1, n // 50)
    y[:k] += 30.0                               # 前 2% 加一个大的正向冲击
    return np.column_stack([np.ones(n), x]), y


def data_hetero(n, seed):
    """异方差：噪声的标准差随 x 变大，y = 1 + x + (0.3 + 0.7x)·ε，x ∈ (0, 3]。不同分位数的斜率不同。"""
    x = 3 * uniforms(seed, n)
    y = 1 + x + (0.3 + 0.7 * x) * normals(seed + 1, n)
    return np.column_stack([np.ones(n), x]), y


if __name__ == "__main__":
    X, y = data_fill(5000, 1); print("logistic:", logistic(X, y).round(4))
    X, y = data_counts(5000, 2); print("poisson:", poisson(X, y).round(4))
    X, y = data_heavy(2000, 3); print("OLS:", np.linalg.lstsq(X, y, rcond=None)[0].round(4), " huber:", huber(X, y).round(4))
    X, y = data_hetero(5000, 4)
    for tau in (0.1, 0.5, 0.9):
        print("quantile", tau, quantile(X, y, tau).round(4))


def data_nonlinear(n, seed):
    """非线性、带交互：y = sin(2·x1)·x2 + 0.3·x1² + 0.3·噪声，x1、x2 ∈ (−2, 2]。"""
    u = uniforms(seed, 2 * n).reshape(n, 2) * 4 - 2
    y = np.sin(2 * u[:, 0]) * u[:, 1] + 0.3 * u[:, 0] ** 2 + 0.3 * normals(seed + 1, n)
    return u, y


def compare_nonlinear(n_train, n_test, seed):
    """在同一份数据上比较几种模型的测试集均方误差（噪声方差 0.09 是下限）。"""
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures
    Xtr, ytr = data_nonlinear(n_train, seed)
    Xte, yte = data_nonlinear(n_test, seed + 100)
    models = {
        "线性回归": LinearRegression(),
        "三次多项式": make_pipeline(PolynomialFeatures(3), LinearRegression()),
        "k 近邻（k=15）": KNeighborsRegressor(n_neighbors=15),
        "随机森林": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=0),
        "梯度提升树": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=0),
    }
    out = {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        out[name] = (float(np.mean((ytr - m.predict(Xtr)) ** 2)), float(np.mean((yte - m.predict(Xte)) ** 2)))
    return out
