"""第 79 题：特征全是类别（例如问卷里每道题选了哪个选项）的样本怎么聚类。

数据：N 个受访者、M 道题、每题 C 个选项；受访者来自 K 个隐藏的群体，每个群体每道题有一个"偏好选项"
（以 P_FAV 的概率选它，其余选项平分剩下的概率）。真实的群体标签只用来评估，不给算法。

  kmodes(X, K, n_init, seed)     Huang 的 k-modes：距离 = 不相同的题数（汉明距离），中心 = 每道题的众数
  kmeans_onehot(X, K)            先独热编码再用 k-means（sklearn）
  hamming_hierarchical(X, K)     汉明距离 + 平均连接的层次聚类（scipy）
  lca(X, K, seed)                潜在类别分析：多项分布的混合模型，用 EM 估计；给出每个人属于每类的概率和 BIC
  缺失的答案记为 -1：hamming 只数双方都回答了的题，众数只看回答了的人，lca 在似然里跳过缺失的题。
  make_ordinal / ordinal_compare   有序选项（0..4 分）：当数值用 k-means 和当类别用 k-modes 的对比。
随机数用 splitmix64，固定种子，结果可以复现。
"""
import numpy as np

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)


def uniforms01(seed, n):
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) * 2.0 ** -53


def make_survey(N=800, M=15, C=4, weights=(0.5, 0.3, 0.2), p_fav=0.6, seed=1):
    """返回 X（N×M 的整数矩阵，取值 0..C−1）、真实群体 z、每个群体的偏好选项 fav（K×M）。"""
    K = len(weights)
    u = uniforms01(seed, K * M + N * (M + 1))
    fav = np.floor(u[:K * M] * C).astype(int).reshape(K, M)
    cum = np.cumsum(weights)
    X = np.empty((N, M), dtype=int)
    z = np.empty(N, dtype=int)
    pos = K * M
    other = (1 - p_fav) / (C - 1)
    for i in range(N):
        g = int(np.searchsorted(cum, u[pos], side="right"))       # 按群体比例抽群体
        g = min(g, K - 1)
        z[i] = g
        pos += 1
        for j in range(M):
            probs = np.full(C, other)
            probs[fav[g, j]] = p_fav
            X[i, j] = min(int(np.searchsorted(np.cumsum(probs), u[pos], side="right")), C - 1)   # 逆分布函数
            pos += 1
    return X, z, fav


def hamming(A, B):
    """A 的每一行和 B 的每一行之间"不同的题数"；A 里缺失（-1）的题不算。"""
    return ((A[:, None, :] != B[None, :, :]) & (A[:, None, :] >= 0)).sum(axis=2)


def mode_rows(X, labels, K, C, old):
    """每一类、每道题取出现最多的选项（平局取编号小的）；空的类保留原来的中心。"""
    centers = old.copy()
    for k in range(K):
        rows = X[labels == k]
        if len(rows) == 0:
            continue
        for j in range(X.shape[1]):
            col = rows[:, j][rows[:, j] >= 0]                              # 只看回答了的人
            if len(col):
                centers[k, j] = int(np.argmax(np.bincount(col, minlength=C)))   # argmax 平局取第一个
    return centers


def init_centers(X, K, seed):
    """用 splitmix 随机挑 K 个不同的行当初始中心（和 C++ 相同）。"""
    N = len(X)
    u = uniforms01(seed, 10 * K + 100)
    chosen, t = [], 0
    while len(chosen) < K:
        i = int(u[t] * N)
        t += 1
        if i not in chosen and not any((X[i] == X[c]).all() for c in chosen):
            chosen.append(i)
    return X[chosen].copy()


def kmodes_once(X, K, C, seed, max_iter=100):
    centers = init_centers(X, K, seed)
    labels = np.full(len(X), -1)
    for it in range(max_iter):
        d = hamming(X, centers)
        new = np.argmin(d, axis=1)                 # 平局取编号小的类
        if (new == labels).all():
            break
        labels = new
        centers = mode_rows(X, labels, K, C, centers)
    cost = int(hamming(X, centers)[np.arange(len(X)), labels].sum())
    return labels, centers, cost, it + 1


def kmodes(X, K, C=4, n_init=10, seed=100):
    """跑 n_init 次不同的初始化，留下总距离（cost）最小的那次。"""
    best = None
    for r in range(n_init):
        res = kmodes_once(X, K, C, seed + r)
        if best is None or res[2] < best[2]:
            best = res
    return best


def onehot(X, C):
    """第 j 题选了 c，就在第 j·C + c 列放 1；缺失（-1）的题整段都是 0。"""
    N, M = X.shape
    out = np.zeros((N, M * C))
    out[np.arange(N)[:, None], np.arange(M) * C + np.maximum(X, 0)] = 1.0
    out.reshape(N, M, C)[X < 0] = 0.0
    return out


def kmeans_onehot(X, K, C=4, seed=0):
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(onehot(X, C))


def hamming_hierarchical(X, K, method="average"):
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist
    Z = linkage(pdist(X, metric="hamming"), method=method)
    return fcluster(Z, K, criterion="maxclust") - 1


def lca(X, K, C=4, seed=0, max_iter=500, tol=1e-8, alpha=1.0):
    """潜在类别分析（多项分布混合模型）的 EM。
    参数：pi[k] 第 k 类的比例；theta[k, j, c] 第 k 类的人在第 j 题选 c 的概率。
    E 步：每个人属于每类的后验概率 r[i, k] ∝ pi[k] · ∏_j theta[k, j, X[i, j]]（用对数相加防止下溢）。
    M 步：pi = r 的列平均；theta[k, j, c] = (Σ_i r[i,k]·[X[i,j]=c] + alpha) / (Σ_i r[i,k] + alpha·C)，
          加 alpha 是平滑：某类里没人选过的选项不会得到概率 0（否则 log 0 = −∞）。
    参数：K 类数；max_iter、tol 停止条件（对数似然的增加小于 tol 就停）；alpha 平滑；seed 初始化。
    EM 只保证收敛到局部最优，所以要多次随机初始化（lca_best），留对数似然最大的。"""
    N, M = X.shape
    rng = np.random.default_rng(seed)
    r = rng.dirichlet(np.ones(K), size=N)                      # 随机的初始软分配
    oh = onehot(X, C).reshape(N, M, C)
    obs = (X >= 0).astype(float)                                 # 哪些题回答了
    ll_old = -np.inf
    for it in range(max_iter):
        nk = r.sum(0)
        pi = nk / N
        theta = (np.einsum("ik,ijc->kjc", r, oh) + alpha) / (np.einsum("ik,ij->kj", r, obs)[:, :, None] + alpha * C)
        logp = np.log(pi)[None, :] + np.einsum("ijc,kjc->ik", oh, np.log(theta))
        mx = logp.max(1, keepdims=True)
        ll = float((mx[:, 0] + np.log(np.exp(logp - mx).sum(1))).sum())   # 对数似然
        r = np.exp(logp - mx)
        r /= r.sum(1, keepdims=True)
        if ll - ll_old < tol:
            break
        ll_old = ll
    n_params = (K - 1) + K * M * (C - 1)
    bic = -2 * ll + n_params * np.log(N)
    return {"labels": r.argmax(1), "resp": r, "pi": pi, "theta": theta, "loglik": ll, "bic": bic, "iters": it + 1}


def lca_best(X, K, C=4, n_init=5):
    return max((lca(X, K, C, seed=s) for s in range(n_init)), key=lambda d: d["loglik"])


def oracle_labels(X, fav, weights=(0.5, 0.3, 0.2), p_fav=0.6, C=4):
    """知道真实参数时的最优分类（贝叶斯规则）：比较 log 比例 + 每题"选了偏好项"的对数概率。任何算法都不可能比它更好。"""
    other = (1 - p_fav) / (C - 1)
    match = (X[:, None, :] == fav[None, :, :])                          # N×K×M：每题是否选了该群体的偏好项
    logp = np.log(np.array(weights))[None, :] + np.where(match, np.log(p_fav), np.log(other)).sum(2)
    return logp.argmax(1)


def ward_onehot(X, K, C=4):
    from scipy.cluster.hierarchy import fcluster, linkage
    return fcluster(linkage(onehot(X, C), method="ward"), K, criterion="maxclust") - 1


def ari(a, b):
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score(a, b))


def compare(X, z, K, C=4):
    out = {}
    out["k-means（独热）"] = ari(kmeans_onehot(X, K, C), z)
    out["k-modes"] = ari(kmodes(X, K, C)[0], z)
    out["层次聚类（汉明，平均连接）"] = ari(hamming_hierarchical(X, K), z)
    out["层次聚类（独热，Ward）"] = ari(ward_onehot(X, K, C), z)
    out["潜在类别分析（EM）"] = ari(lca_best(X, K, C)["labels"], z)
    return out



def drop_answers(X, frac, seed=11):
    """随机把 frac 比例的答案变成缺失（-1）。"""
    Xm = X.copy()
    Xm[uniforms01(seed, X.size).reshape(X.shape) < frac] = -1
    return Xm


def fill_mode(X):
    """最简单的补法：缺失的答案用这道题全体的众数代替。"""
    Xf = X.copy()
    for j in range(X.shape[1]):
        col = X[:, j]
        Xf[col < 0, j] = int(np.argmax(np.bincount(col[col >= 0])))
    return Xf


def missing_compare(X, z, fracs=(0.0, 0.2, 0.4, 0.6), K=3, C=4):
    """缺失越来越多时：LCA 跳过缺失、k-modes 只数回答了的题、先用众数补再做 k-modes，三者和真实人群的 ARI。"""
    out = []
    for f in fracs:
        Xm = drop_answers(X, f)
        out.append((f, ari(lca_best(Xm, K, C)["labels"], z), ari(kmodes(Xm, K, C)[0], z), ari(kmodes(fill_mode(Xm), K, C)[0], z)))
    return out


def make_ordinal(N=600, M=10, shift=0.8, sd=1.0, seed=5):
    """有序选项：三个人群的潜在分数均值是 -shift、0、+shift（每题相同），加噪声后切成 0..4 五档。"""
    u = uniforms01(seed, 2 * N * M + N)
    z = np.floor(u[:N] * 3).astype(int)
    u1, u2 = u[N:N + N * M].reshape(N, M), u[N + N * M:].reshape(N, M)
    e = np.sqrt(-2 * np.log(u1 + 2.0 ** -53)) * np.cos(2 * np.pi * u2)      # Box–Muller
    latent = (z[:, None] - 1) * shift + sd * e
    X = np.clip(np.round(latent + 2), 0, 4).astype(int)
    return X, z


def ordinal_compare(X, z, K=3):
    """同一份有序数据：k-means 把 0..4 当数值，k-modes 和 LCA 把它们当没有顺序的类别。"""
    from sklearn.cluster import KMeans
    num = KMeans(n_clusters=K, n_init=10, random_state=0).fit_predict(X.astype(float))
    return {"k-means（当数值）": ari(num, z), "k-modes（当类别）": ari(kmodes(X, K, 5)[0], z),
            "LCA（当类别）": ari(lca_best(X, K, 5)["labels"], z)}

if __name__ == "__main__":
    X, z, fav = make_survey()
    print(X[:5], z[:5], np.bincount(z))
    lab, cen, cost, it = kmodes(X, 3)
    print("k-modes cost", cost, "iters", it, "ARI", ari(lab, z))
    print(compare(X, z, 3))
    for K in range(1, 6):
        print(K, round(lca_best(X, K)["bic"], 1))
