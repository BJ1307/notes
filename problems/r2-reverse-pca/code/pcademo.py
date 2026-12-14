"""PCA 怎么实现：演示数据、特征分解和 SVD 两条路线的对比、幂迭代的收敛、标准化的影响。只用来核对页面。"""
import numpy as np


def factor_data(n=500, seed=0):
    """5 只"股票"的日收益（单位：%）：一个市场因子 + 一个行业因子 + 各自的噪声。前 3 只同行业。"""
    rng = np.random.default_rng(seed)
    m = rng.normal(0, 1.0, n)
    s = rng.normal(0, 0.6, n)
    load_m = np.array([1.0, 0.9, 1.1, 0.8, 1.2])
    load_s = np.array([1.0, 1.0, 1.0, -0.8, -0.8])
    noise = rng.normal(0, 0.5, (n, 5))
    return m[:, None] * load_m + s[:, None] * load_s + noise


def two_d(n=200, seed=1):
    """二维的例子：沿 (2, 1) 方向拉长的一团点，中心在 (3, 2)。"""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1, (n, 2)) * [2.0, 0.5]
    th = np.arctan2(1, 2)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return z @ R.T + [3.0, 2.0]


def eig_route(X):
    """另一条路线：先算协方差矩阵，再做特征分解，按特征值从大到小排。"""
    Xc = X - X.mean(0)
    C = Xc.T @ Xc / (len(X) - 1)
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    return w[order], V[:, order]


def power_trace(C, iters=30, seed=0):
    """幂迭代每一步的向量和真实第一特征向量的夹角（度）。"""
    w, V = np.linalg.eigh(C)
    v1 = V[:, -1]
    v = np.random.default_rng(seed).normal(size=C.shape[0])
    v /= np.linalg.norm(v)
    out = []
    for _ in range(iters):
        out.append(np.degrees(np.arccos(min(1.0, abs(v @ v1)))))
        v = C @ v
        v /= np.linalg.norm(v)
    return np.array(out), w[::-1]


def precision_demo(eps=1e-9):
    """两列几乎相同：X 的最小奇异值约为 eps 量级。SVD 直接算得出来，先算 XᵀX 再开方就丢了。"""
    rng = np.random.default_rng(3)
    a = rng.normal(0, 1, 100)
    b = rng.normal(0, 1, 100)
    X = np.column_stack([a, a + eps * b])
    X = X - X.mean(0)
    s_svd = np.linalg.svd(X, compute_uv=False)
    w = np.linalg.eigvalsh(X.T @ X)
    s_eig = np.sqrt(np.clip(w[::-1], 0, None))
    # 理论值（准到 eps 的一阶）：方向 (1, −1)/√2 上，Xv = −eps·b/√2，再去掉 b 里能被 a 解释的部分
    truth = eps * np.linalg.norm(b - b.mean()) * np.sqrt(1 - np.corrcoef(a, b)[0, 1] ** 2) / np.sqrt(2)
    return s_svd, s_eig, truth
