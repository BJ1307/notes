"""SVM 和逻辑回归：损失函数、只依赖支持向量、离群点的影响；ROC 曲线的 O(n log n) 算法和 O(n²) 的笨办法。只用来核对页面。"""
import time

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

import roc_exam as E


def blobs(n=200, sep=2.5, seed=0):
    """两类二维正态，中心在 (±sep/2, 0)。"""
    rng = np.random.default_rng(seed)
    y = np.r_[np.zeros(n // 2), np.ones(n // 2)].astype(int)
    X = rng.normal(0, 1, (n, 2))
    X[:, 0] += np.where(y == 1, sep / 2, -sep / 2)
    return X, y


def add_outlier(X, y, point=(12.0, 6.0), label=0, k=1):
    """加 k 个标错/离得很远的点：位置在正类那边很远处，标签却是负类。"""
    P = np.tile(np.array(point, float), (k, 1))
    return np.vstack([X, P]), np.r_[y, np.full(k, label)]


def fit_both(X, y, C=1.0):
    lr = LogisticRegression(C=C, max_iter=10000).fit(X, y)
    sv = SVC(kernel="linear", C=C).fit(X, y)
    return lr, sv


def boundary(model):
    """决策边界 w·x + b = 0 的法向量方向（角度，度）和截距在 x 轴上的位置。"""
    w = model.coef_.ravel()
    b = float(np.ravel(model.intercept_)[0])
    ang = np.degrees(np.arctan2(w[1], w[0]))
    return ang, -b / w[0]


def influence_shift(C=1.0, k=1, point=(12.0, 6.0)):
    X, y = blobs()
    lr0, sv0 = fit_both(X, y, C)
    Xo, yo = add_outlier(X, y, point, 0, k)
    lr1, sv1 = fit_both(Xo, yo, C)
    out = {}
    for name, m0, m1, Xa, ya in [("逻辑回归", lr0, lr1, X, y), ("线性 SVM", sv0, sv1, X, y)]:
        a0, c0 = boundary(m0)
        a1, c1 = boundary(m1)
        acc = (m1.predict(Xa) == ya).mean()
        out[name] = {"角度变化": a1 - a0, "截距位置变化": c1 - c0, "原数据准确率": acc}
    return out


def far_points_effect(C=1.0):
    """在正类那边、离边界很远的地方加 50 个分对的正类点：SVM 完全不变（它们不是支持向量），逻辑回归会动一点。"""
    X, y = blobs()
    lr0, sv0 = fit_both(X, y, C)
    rng = np.random.default_rng(5)
    far = rng.normal(0, 0.3, (50, 2)) + np.array([8.0, 0.0])
    lr1, sv1 = fit_both(np.vstack([X, far]), np.r_[y, np.ones(50, int)], C)
    return {"逻辑回归": np.abs(lr1.coef_ - lr0.coef_).max(), "线性 SVM": np.abs(sv1.coef_ - sv0.coef_).max(),
            "SVM 支持向量个数": int(sv1.n_support_.sum())}


def roc_naive(scores, labels):
    """笨办法：对每个不同的阈值重新数一遍 TP、FP，O(n²)。"""
    th = np.unique(scores)[::-1]
    P, N = labels.sum(), (1 - labels).sum()
    tpr, fpr = [0.0], [0.0]
    for t in th:
        pred = scores >= t
        tpr.append((pred & (labels == 1)).sum() / P)
        fpr.append((pred & (labels == 0)).sum() / N)
    return np.array(fpr), np.array(tpr)


def auc_rank(scores, labels):
    """Mann–Whitney：AUC = P(随机一个正类的分数 > 随机一个负类的分数) + ½ P(相等)。用秩算，O(n log n)。"""
    r = rankdata(scores)
    P, N = labels.sum(), (1 - labels).sum()
    return (r[labels == 1].sum() - P * (P + 1) / 2) / (P * N)


def auc_pairs(scores, labels):
    """直接数所有正负对，O(n²)，n 小时核对用。"""
    pos, neg = scores[labels == 1], scores[labels == 0]
    d = pos[:, None] - neg[None, :]
    return ((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size


def timing(ns=(1000, 2000, 4000, 8000, 16000), seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for n in ns:
        s = rng.normal(size=n)
        y = (rng.random(n) < 0.3).astype(int)
        t0 = time.perf_counter(); E.roc_curve(s, y); t1 = time.perf_counter()
        roc_naive(s, y); t2 = time.perf_counter()
        out.append((n, t1 - t0, t2 - t1))
    return out


def imbalanced_metrics(n=100000, pos_rate=0.01, seed=0):
    """正类只占 1% 时：全猜负类的准确率 99%；一个有用的分类器在准确率、精确率、召回率、AUC、平均精确率上的表现。"""
    from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score, log_loss
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < pos_rate).astype(int)
    s = rng.normal(0, 1, n) + 2.0 * y               # 正类的分数平均高 2 个标准差
    logit = np.log(pos_rate / (1 - pos_rate)) + 2.0 * s - 2.0   # 真实的后验对数几率：正类 N(2, 1)、负类 N(0, 1)
    p = 1 / (1 + np.exp(-logit))                                 # 校准好的概率
    pred = (p >= 0.5).astype(int)
    return {"全猜负类的准确率": 1 - y.mean(), "分类器的准确率": (pred == y).mean(), "精确率": precision_score(y, pred),
            "召回率": recall_score(y, pred), "F1": f1_score(y, pred), "ROC AUC": roc_auc_score(y, s),
            "平均精确率（PR 曲线下面积）": average_precision_score(y, s), "对数损失": log_loss(y, p), "正类比例（PR 的基准）": y.mean()}


def outlier_study(points=((12.0, 6.0), (6.0, 3.0), (0.5, 0.5)), seeds=range(20), C=1.0):
    """对 20 份随机数据，在不同位置加一个标成负类的点，决策边界方向改变的平均绝对角度（度）。"""
    res = {}
    for pt in points:
        d = {"逻辑回归": [], "线性 SVM": []}
        for s in seeds:
            X, y = blobs(seed=s)
            lr0, sv0 = fit_both(X, y, C)
            Xo, yo = add_outlier(X, y, pt, 0, 1)
            lr1, sv1 = fit_both(Xo, yo, C)
            d["逻辑回归"].append(abs(boundary(lr1)[0] - boundary(lr0)[0]))
            d["线性 SVM"].append(abs(boundary(sv1)[0] - boundary(sv0)[0]))
        res[pt] = {k: float(np.mean(v)) for k, v in d.items()}
    return res
