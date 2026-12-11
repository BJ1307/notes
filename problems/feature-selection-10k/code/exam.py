# 考场版：三段函数，对应三问
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def stable_screen(ic, groups, keep=300, min_agree=0.8):
    """ic[j, s]：特征 j 在切片 s 上的 IC；groups：若干布尔掩码（每个时期、每个资产、每个状态各一个）。
    同号比例 ≥ min_agree 的特征里，按“最差那组的同向平均 IC”从大到小取 keep 个。"""
    sgn = np.sign(ic.mean(1))
    agree = (np.sign(ic) == sgn[:, None]).mean(1)
    worst = np.min([sgn * ic[:, g].mean(1) for g in groups], axis=0)
    score = np.where(agree >= min_agree, worst, -np.inf)
    return np.argsort(-score)[:keep]


def forward_select(X, y, k=30):
    """每步选和残差偏相关最大的特征，再把它的方向从所有候选和残差里正交掉。O(n·p·k)。"""
    R = (X - X.mean(0)) / X.std(0)
    r = y - y.mean()
    chosen = []
    for _ in range(k):
        nrm = np.linalg.norm(R, axis=0)
        s = np.abs(R.T @ r) / np.where(nrm > 1e-8, nrm, np.inf)
        s[chosen] = -1
        j = int(np.argmax(s))
        q = R[:, j] / nrm[j]
        R -= np.outer(q, q @ R)
        r -= q * (q @ r)
        chosen.append(j)
    return chosen


def corr_clusters(X, thresh=0.4):
    """|相关| ≥ thresh 的特征归为一簇（平均连接的层次聚类）。返回每个特征的簇编号。"""
    D = 1 - np.abs(np.corrcoef(X, rowvar=False))
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), "average"), 1 - thresh, "distance")
