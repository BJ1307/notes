"""第 100 题：10,000 个 tick 级特征，最后只能用 30 个。

模拟数据的结构（每一行是一个时刻的样本）：
  40 个真正的信号因子 s_k（彼此独立），目标 y = Σ β_k s_k + 噪声，在所有时期、资产、状态里都成立；
  特征 0–999：每个因子 25 个“版本”（不同回看窗口），和因子的相关 0.6–0.95，同一因子的版本彼此高度相关；
  特征 1000–1499：只在高波动状态里有用（训练期）；
  特征 1500–1999：只在第 0 期有用（之后失效）；
  特征 2000–2499：只在资产 0 上有用（训练期）；
  特征 2500–2999：都和一个不预测 y 的“市场因子”相关（制造大片相关）；
  特征 3000–9999：纯噪声。
  局部有效的三类（1000–2499）到了测试期都不再有用——这是“要求稳定性”背后的假设：只在局部有效的关系多半是噪声或已经失效。
切片：3 个时期 × 2 个资产 × 2 个市场状态 = 12 片，每片 2000 行；测试集是之后的第 4 个时期（4 片）。
"""
import time

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

P, N_FACT, N_VER = 10_000, 40, 25
FAM = {"signal": (0, 1000), "regime": (1000, 1500), "decay": (1500, 2000), "asset": (2000, 2500), "market": (2500, 3000), "noise": (3000, P)}
N_LOC = 20                                            # 每类局部特征有 20 个驱动，每个驱动 25 个版本
CHUNK = 1000


def family(j):
    return next(k for k, (a, b) in FAM.items() if a <= j < b)


def betas(seed=0):
    rng = np.random.default_rng(seed)
    return rng.choice([-1, 1], N_FACT) * rng.uniform(0.03, 0.09, N_FACT)


def ver_rho(seed=0):
    rng = np.random.default_rng(seed + 1)
    return rng.uniform(0.6, 0.95, (N_FACT, N_VER))


def slice_latent(period, asset, regime, n, seed=0):
    """一片数据的隐变量和目标。"""
    rng = np.random.default_rng([seed, period, asset, regime, 7])
    S = rng.standard_normal((n, N_FACT))
    L = rng.standard_normal((n, 3 * N_LOC))           # 三类局部特征的驱动：状态、时期、资产
    M = rng.standard_normal(n)                        # 市场因子（不预测 y）
    vol = 1.6 if regime else 1.0
    y = S @ betas(seed) + vol * rng.standard_normal(n)
    g = np.random.default_rng(seed + 2).choice([-1, 1], 3 * N_LOC) * 0.12
    train = period < 3
    on = np.r_[np.full(N_LOC, regime == 1 and train), np.full(N_LOC, period == 0), np.full(N_LOC, asset == 0 and train)]
    y += L @ (g * on)
    return S, L, M, y


def slice_features(lat, cols, period, asset, regime, seed=0):
    """按需生成这一片的若干列（确定性：同一片同一列每次都一样）。"""
    S, L, M, y = lat
    n = len(y)
    rho = ver_rho(seed)
    out = np.empty((n, len(cols)))
    for c0 in range(0, P, CHUNK):
        sel = [i for i, j in enumerate(cols) if c0 <= j < c0 + CHUNK]
        if not sel:
            continue
        rng = np.random.default_rng([seed, period, asset, regime, c0])
        E = rng.standard_normal((n, CHUNK))            # 这一块所有列的特有噪声
        for i in sel:
            j = cols[i]
            e = E[:, j - c0]
            f = family(j)
            if f == "signal":
                k, v = divmod(j, N_VER)
                out[:, i] = rho[k, v] * S[:, k] + np.sqrt(1 - rho[k, v] ** 2) * e
            elif f in ("regime", "decay", "asset"):
                out[:, i] = 0.8 * L[:, (j - 1000) // N_VER] + 0.6 * e   # 1000–2499 依次是状态、时期、资产的驱动
            elif f == "market":
                out[:, i] = 0.7 * M + np.sqrt(1 - 0.49) * e
            else:
                out[:, i] = e
    return out


SLICES = [(p, a, r) for p in range(3) for a in range(2) for r in range(2)]
TEST = [(3, a, r) for a in range(2) for r in range(2)]


def slice_ic_all(n=2000, seed=0, slices=SLICES):
    """第一阶段：每一片上 10,000 个单变量相关（IC）。按块生成，内存只有一块。"""
    IC = np.zeros((P, len(slices)))
    allcols = list(range(P))
    for si, (p, a, r) in enumerate(slices):
        lat = slice_latent(p, a, r, n, seed)
        y = lat[-1]; yc = (y - y.mean()) / y.std()
        for c0 in range(0, P, CHUNK):
            X = slice_features(lat, allcols[c0:c0 + CHUNK], p, a, r, seed)
            Xc = (X - X.mean(0)) / X.std(0)
            IC[c0:c0 + CHUNK, si] = Xc.T @ yc / len(y)
    return IC


def scores(IC, n=2000, slices=SLICES):
    """几种第一阶段打分。"""
    K = IC.shape[1]
    mean = IC.mean(1)
    sd = IC.std(1, ddof=1)
    sgn = np.sign(mean)
    agree = (np.sign(IC) == sgn[:, None]).mean(1)              # 同号的片的比例
    sl = np.array(slices)
    groups = [sl[:, 0] == v for v in range(3)] + [sl[:, 1] == v for v in range(2)] + [sl[:, 2] == v for v in range(2)]
    worst = np.min([sgn * IC[:, g].mean(1) for g in groups], axis=0)  # 最差的时期 / 资产 / 状态里的（同向）平均 IC
    return {
        "合并 IC 的绝对值（只看全样本）": np.abs(mean),
        "IC 的 t 值（切片均值 / 标准误）": np.abs(mean) / (sd / np.sqrt(K)),
        "稳定性：同号 ≥ 10/12，按最差分组的 IC 排": np.where(agree >= 10 / 12, worst, -1.0),
    }


def take_top(score, m):
    return np.sort(np.argsort(-score)[:m])


def family_counts(sel):
    return {f: int(np.sum((sel >= a) & (sel < b))) for f, (a, b) in FAM.items()}


def build(cols, slices, n=2000, seed=0):
    Xs, ys = [], []
    for (p, a, r) in slices:
        lat = slice_latent(p, a, r, n, seed)
        Xs.append(slice_features(lat, list(cols), p, a, r, seed)); ys.append(lat[-1])
    return np.vstack(Xs), np.concatenate(ys)


# ---------- 第二阶段：从 200–500 个选到 30 个 ----------


def standardize(X, mu=None, sd=None):
    mu = X.mean(0) if mu is None else mu
    sd = X.std(0) if sd is None else sd
    return (X - mu) / sd, mu, sd


def forward_orth(X, y, k):
    """前向选择：每一步挑“和当前残差的相关最大”的特征，比较前先把已选特征的部分从候选里正交掉。"""
    Z = (X - X.mean(0)) / X.std(0)
    r = y - y.mean()
    Q = []                                                 # 已选特征的正交基
    R = Z.copy()                                           # 正交化以后的候选
    chosen = []
    for _ in range(k):
        norms = np.sqrt((R * R).sum(0))
        norms[chosen] = np.inf
        score = np.abs(R.T @ r) / np.where(norms > 1e-8, norms, np.inf)   # 偏相关（差一个常数）
        j = int(np.argmax(score))
        q = R[:, j] / np.linalg.norm(R[:, j])
        chosen.append(j)
        R -= np.outer(q, q @ R)                            # 所有候选去掉新方向
        r = r - q * (q @ r)                                # 残差去掉新方向
        Q.append(q)
    return chosen


def top_univariate(X, y, k):
    Z = (X - X.mean(0)) / X.std(0)
    ic = np.abs(Z.T @ (y - y.mean()))
    return list(np.argsort(-ic)[:k])


def cluster_reps(X, score, thresh=0.4):
    """按 |相关| 做层次聚类（平均连接），距离 1 − |ρ| < 1 − thresh 的归为一簇；每簇留分数最高的一个。"""
    C = np.corrcoef(X, rowvar=False)
    Dm = 1 - np.abs(C)
    np.fill_diagonal(Dm, 0)
    lab = fcluster(linkage(squareform(Dm, checks=False), "average"), 1 - thresh, "distance")
    reps = [int(np.flatnonzero(lab == c)[np.argmax(score[lab == c])]) for c in np.unique(lab)]
    return lab, reps


def fit_ridge(X, y, lam=1.0):
    Z, mu, sd = standardize(X)
    b = np.linalg.solve(Z.T @ Z + lam * len(y) * 0.001 * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return lambda Xn: y.mean() + ((Xn - mu) / sd) @ b


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def factors_covered(cols):
    return len({c // N_VER for c in cols if c < 1000})


# ---------- PCA 的复杂度 ----------


def pca_timing(ps=(250, 500, 1000, 2000), n=4000, k=20, seed=0):
    from sklearn.utils.extmath import randomized_svd
    rng = np.random.default_rng(seed)
    rows = []
    for p in ps:
        X = rng.standard_normal((n, p)); X -= X.mean(0)
        t0 = time.perf_counter(); Cv = X.T @ X / (n - 1); t1 = time.perf_counter()
        np.linalg.eigh(Cv); t2 = time.perf_counter()
        np.linalg.svd(X, full_matrices=False); t3 = time.perf_counter()
        randomized_svd(X, k, n_iter=4, random_state=0); t4 = time.perf_counter()
        rows.append((p, t1 - t0, t2 - t1, t3 - t2, t4 - t3))
    return rows


def fit_exponent(ps, ts):
    return float(np.polyfit(np.log(ps), np.log(ts), 1)[0])


def cluster_composites(X, lab, score, y):
    """每簇做一个合成特征：簇内特征标准化、按和 y 的相关方向对齐后取平均。返回 (合成矩阵, 每簇的分数)。"""
    Z = (X - X.mean(0)) / X.std(0)
    sgn = np.sign(Z.T @ (y - y.mean()))
    cl = np.unique(lab)
    comp = np.column_stack([(Z[:, lab == c] * sgn[lab == c]).mean(1) for c in cl])
    return comp, np.array([score[lab == c].max() for c in cl]), cl


# ---------- 拓展 ----------

def gate_rates(IC, need=10):
    """拓展 1：各类特征通过“12 片里至少 need 片同号”的比例，以及按二项分布算的理论值。
    纯噪声：每片同号的概率 1/2；只在 m 片有效的局部特征：其余 12 − m 片各 1/2，有效的 m 片都同号；
    稳定信号：每片同号的概率 Φ(平均 IC / 每片 IC 的噪声标准差)。"""
    from scipy.stats import binom, norm
    K = IC.shape[1]
    fam = np.array([family(j) for j in range(IC.shape[0])])
    sgn = np.sign(IC.mean(1))
    ok = (np.sign(IC) == sgn[:, None]).sum(1) >= need
    sd = 1 / np.sqrt(2000)
    mu = np.abs(IC.mean(1))[fam == "signal"].mean()
    theory = {"signal": binom.sf(need - 1, K, norm.cdf(mu / sd)), "regime": binom.sf(need - 6 - 1, K - 6, 0.5),
              "decay": binom.sf(need - 4 - 1, K - 4, 0.5), "asset": binom.sf(need - 6 - 1, K - 6, 0.5),
              "market": float("nan"), "noise": 2 * binom.sf(need - 1, K, 0.5)}
    return {f: (float(ok[fam == f].mean()), float(theory[f])) for f in FAM}, float(mu)


def stop_curve(Xtr, ytr, Xte, yte, ks=(10, 20, 30, 40, 60, 80, 100, 120)):
    """拓展 2：前向选择加到 k 个时，训练集和测试期的 R²。"""
    order = forward_orth(Xtr, ytr, max(ks))
    out = []
    for k in ks:
        f = fit_ridge(Xtr[:, order[:k]], ytr)
        out.append((k, r2(ytr, f(Xtr[:, order[:k]])), r2(yte, f(Xte[:, order[:k]]))))
    return out
