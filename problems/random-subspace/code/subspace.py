"""随机子空间投影：讲义里用到的所有函数。

记号：v 是 n 维向量；U 是 n×k 矩阵，列是子空间的一组标准正交基；P = U Uᵀ 是投影矩阵；v̂ = P v。
批量计算时 U 的形状是 (T, n, k)：T 个子空间叠在一起。
"""
import numpy as np


# ---------------------------------------------------------------- 生成随机子空间
def random_basis(T, n, k, rng, kind="gauss", sign_fix=False):
    """T 个 n×k 的标准正交基。

    kind:
      gauss      元素独立标准正态，再做 QR。正态分布在旋转下不变，所以张成的子空间是均匀的（正确做法）。
      unif01     元素独立 [0,1] 均匀，再做 QR。错误：所有元素都是正的，偏向 (1,1,...,1) 方向。
      unifpm     元素独立 [-1,1] 均匀，再做 QR。只在"换坐标顺序、翻坐标符号"下不变，在一般旋转下不是。
      coord      随机挑 k 个坐标轴（随机子空间方法 / 特征子集）。
    sign_fix：把 Q 的每一列乘上 R 对角元的符号，让 U 本身（而不只是它张成的子空间）也是均匀的（Mezzadri 2007）。
    """
    if kind == "coord":
        idx = np.argsort(rng.random((T, n)), axis=1)[:, :k]          # 每行随机挑 k 个不同的坐标
        U = np.zeros((T, n, k))
        U[np.arange(T)[:, None], idx, np.arange(k)[None, :]] = 1.0
        return U
    if kind == "gauss":
        G = rng.standard_normal((T, n, k))
    elif kind == "unif01":
        G = rng.random((T, n, k))
    elif kind == "unifpm":
        G = rng.uniform(-1, 1, (T, n, k))
    else:
        raise ValueError(kind)
    Q, R = np.linalg.qr(G)
    if sign_fix:
        Q = Q * np.sign(np.diagonal(R, axis1=1, axis2=2))[:, None, :]
    return Q


def project(U, v):
    """每个子空间上的 v̂ = U (Uᵀ v)。先算 k 维的 Uᵀv，再乘回去，不形成 n×n 的 P。返回 (T, n)。"""
    y = np.einsum("tjk,j->tk", U, v)          # y = Uᵀ v，形状 (T, k)
    return np.einsum("tjk,tk->tj", U, y)


def mean_P(U):
    """E[U Uᵀ] 的估计（n×n）。"""
    return np.einsum("tik,tjk->ij", U, U) / U.shape[0]


# ---------------------------------------------------------------- 理论值
def theory(v, n, k):
    """题目的答案和两个二阶量：E[v̂]，E‖v̂‖²，E‖v̂ − (k/n)v‖²。"""
    vv = float(v @ v)
    r = k / n
    return r * v, r * vv, r * (1 - r) * vv


def beta_var(n, k):
    """‖Uᵀv‖²/‖v‖² ~ Beta(k/2, (n−k)/2) 的方差 = 2k(n−k) / (n²(n+2))。"""
    return 2 * k * (n - k) / (n ** 2 * (n + 2))


def coord_var(v, k):
    """随机挑 k 个坐标轴时，‖Pv‖²/‖v‖² 的方差（不放回抽样）：k(n−k)/(n−1) · w 的总体方差，w_i = v_i²/‖v‖²。"""
    n = len(v)
    w = v ** 2 / (v @ v)
    return k * (n - k) / (n - 1) * np.var(w)


# ---------------------------------------------------------------- 最简单的例子 n=2, k=1
def line_projections(theta, v):
    """方向角为 theta 的过原点直线上，v 的投影点。返回 (len(theta), 2)。"""
    u = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    return u * (u @ v)[:, None]


# ---------------------------------------------------------------- 随机投影降维（JL）
def jl_ratios(Xpts, k, rng):
    """把点集 Xpts（N×n）用 sqrt(n/k)·Uᵀ 投影到 k 维，返回所有点对的"投影后距离² / 原距离²"。"""
    N, n = Xpts.shape
    U = random_basis(1, n, k, rng)[0]
    Y = np.sqrt(n / k) * Xpts @ U
    iu = np.triu_indices(N, 1)
    d0 = ((Xpts[:, None, :] - Xpts[None, :, :]) ** 2).sum(-1)[iu]
    d1 = ((Y[:, None, :] - Y[None, :, :]) ** 2).sum(-1)[iu]
    return d1 / d0


# ---------------------------------------------------------------- 回归里的用途
def whiten(Xtr):
    """标准化后再白化：返回 (mu, W)，使 Z = (X − mu) W 在训练集上满足 ZᵀZ / m = I。"""
    mu = Xtr.mean(0)
    C = np.cov(Xtr - mu, rowvar=False, bias=True)
    ev, V = np.linalg.eigh(C)
    W = V @ np.diag(ev ** -0.5) @ V.T
    return mu, W


def compressed_fit(Z, y, U):
    """在压缩后的特征 Z U 上做最小二乘，再把系数映射回原来的 n 维：β = U c。"""
    c = np.linalg.lstsq(Z @ U, y, rcond=None)[0]
    return U @ c


def subspace_ensemble(Xtr, ytr, k, B, rng):
    """随机子空间方法（特征子集）：B 次，每次随机挑 k 个特征做最小二乘，没挑到的系数记 0，最后取平均。"""
    n = Xtr.shape[1]
    beta = np.zeros(n)
    for _ in range(B):
        S = rng.choice(n, k, replace=False)
        beta[S] += np.linalg.lstsq(Xtr[:, S], ytr, rcond=None)[0]
    return beta / B


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n, k, T = 5, 2, 200_000
    v = np.array([3.0, -1.0, 2.0, 0.5, 1.0])
    vh = project(random_basis(T, n, k, rng), v)
    print(vh.mean(0), theory(v, n, k)[0])
