"""第 94 题：超参数搜索里，宁要平坦的高原，不要孤立的尖峰。

设定：超参数 θ ∈ [0, 1]，在 G 个格点上评估。真实的期望表现 g(θ) = 一个宽的山包 + 一个窄而略高的尖峰。
每次评估有噪声：f(θ) = g(θ) + ε，ε ~ N(0, σ²)（验证集有限）。上线以后实际生效的参数会漂移：θ + δ，δ ~ N(0, τ²)
（数据分布变化、实现细节、参数在不同品种上的差异）。我们真正关心的是稳健价值 R(θ) = E_δ[g(θ + δ)]。

  landscape(seed)                 随机生成一个“山包 + 尖峰”的真实表现，返回 (g, R, 参数)；R 有闭式（高斯核卷积）
  observe(g, sigma, seed, folds)  两份独立的噪声评估（相当于两个验证折）
  select_raw(f)                   直接取最大
  smooth(f, h)                    高斯核平滑：S_h(θ) = Σ w(θ−θ')f(θ') / Σ w
  select_smooth(f, h)             平滑后取最大
  select_mean_sd(f, r, lam)       邻域均值 − λ·邻域标准差
  select_worst(f, r)              邻域里的最小值最大（最坏情况）
  gp_fit(theta, f)                高斯过程：用边际似然在一个小网格上选长度尺度和噪声，返回后验均值和标准差
  select_gp(f, kappa, ells)       GP 后验均值 − κ·后验标准差 取最大；ells 是允许的长度尺度
  select_nested(f1, f2, hs, tau)  用第一折选 θ、第二折按漂移邻域打分，选出带宽 h*，再在两折平均上用 h* 选 θ
  evaluate(methods, reps, ...)    很多随机地形上比较各方法：稳健遗憾、选中尖峰的比例
  h_vs_tau(...)                   漂移 τ 不同时，最好的带宽 h 跟着变；嵌套验证选出来的 h 是否跟得上
  noise_only(reps, ...)           没有真尖峰、只有噪声时：直接取最大的“乐观偏差”
  adaptive_search(...)            预算有限的序贯搜索：先粗搜，再按当前带宽在候选附近加密、对候选做重复评估
"""
import numpy as np

G = 201
THETA = np.linspace(0.0, 1.0, G)


def bump(theta, c, w, amp):
    return amp * np.exp(-0.5 * ((theta - c) / w) ** 2)


def bump_robust(theta, c, w, amp, tau):
    """高斯山包和 N(0, τ²) 卷积以后还是高斯山包：宽度变成 √(w² + τ²)，高度乘以 w/√(w² + τ²)。"""
    s = np.sqrt(w * w + tau * tau)
    return amp * (w / s) * np.exp(-0.5 * ((theta - c) / s) ** 2)


def landscape(seed, tau=0.02, spike=True):
    """两个“真”的山包（宽度 0.02–0.12、高度 0.8–1.0，一宽一窄）加一个窄而更高的尖峰（宽度 0.003–0.008、高度 1.05–1.3）。"""
    rng = np.random.default_rng(seed)
    while True:
        cs_ = rng.uniform(0.08, 0.92, 3)
        if min(abs(cs_[0] - cs_[1]), abs(cs_[0] - cs_[2]), abs(cs_[1] - cs_[2])) > 0.2:
            break
    params = [(cs_[0], rng.uniform(0.06, 0.12), rng.uniform(0.8, 1.0)),
              (cs_[1], rng.uniform(0.02, 0.04), rng.uniform(0.8, 1.0))]
    if spike:
        params.append((cs_[2], rng.uniform(0.003, 0.008), rng.uniform(1.05, 1.3)))
    g = sum(bump(THETA, *p) for p in params)
    R = sum(bump_robust(THETA, *p, tau) for p in params)
    return g, R, params


def observe(g, sigma, seed, folds=2):
    rng = np.random.default_rng(seed)
    return [g + sigma * rng.standard_normal(len(g)) for _ in range(folds)]


def select_raw(f):
    return int(np.argmax(f))


_KCACHE = {}


def kernel_matrix(h, theta=THETA):
    """行归一化的高斯核矩阵：第 i 行是以 θ_i 为中心、宽度 h 的权重。同一个 h 只算一次。"""
    key = (h, len(theta))
    if theta is THETA and key in _KCACHE:
        return _KCACHE[key]
    d = theta[:, None] - theta[None, :]
    W = np.exp(-0.5 * (d / h) ** 2)
    W = W / W.sum(1, keepdims=True)
    if theta is THETA:
        _KCACHE[key] = W
    return W


def smooth(f, h, theta=THETA):
    return kernel_matrix(h, theta) @ f


def select_smooth(f, h):
    return int(np.argmax(smooth(f, h)))


def select_mean_sd(f, r, lam):
    out = np.empty(len(f))
    for i in range(len(f)):
        m = np.abs(THETA - THETA[i]) <= r + 1e-12
        out[i] = f[m].mean() - lam * f[m].std()
    return int(np.argmax(out))


def select_worst(f, r):
    out = np.array([f[np.abs(THETA - t) <= r + 1e-12].min() for t in THETA])
    return int(np.argmax(out))


def gp_fit(theta, f, ells=(0.01, 0.02, 0.04, 0.08, 0.16), noises=(0.02, 0.05, 0.1, 0.2), grid=THETA):
    """零均值（对 f 先减去均值）、RBF 核的高斯过程。在 (长度尺度, 噪声) 的小网格上最大化边际似然。"""
    y = f - f.mean()
    sf2 = float(np.var(y))
    best = None
    for ell in ells:
        Kxx = sf2 * np.exp(-0.5 * ((theta[:, None] - theta[None, :]) / ell) ** 2)
        for sn in noises:
            K = Kxx + sn * sn * np.eye(len(theta))
            L = np.linalg.cholesky(K)
            alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
            lml = -0.5 * y @ alpha - np.log(np.diag(L)).sum()
            if best is None or lml > best[0]:
                best = (lml, ell, sn, L, alpha)
    lml, ell, sn, L, alpha = best
    Ks = sf2 * np.exp(-0.5 * ((grid[:, None] - theta[None, :]) / ell) ** 2)
    mu = Ks @ alpha + f.mean()
    v = np.linalg.solve(L, Ks.T)
    sd = np.sqrt(np.maximum(sf2 - np.sum(v * v, 0), 0))
    return mu, sd, ell, sn


def select_gp(f, kappa=0.0, ells=(0.01, 0.02, 0.04, 0.08, 0.16)):
    mu, sd, ell, sn = gp_fit(THETA, f, ells=ells)
    return int(np.argmax(mu - kappa * sd))


def select_nested(f1, f2, hs, tau):
    """用 f1 按带宽 h 选出 θ_h，用 f2 在 θ_h 附近按漂移分布（宽度 τ）加权打分；两折互换再做一遍取平均。"""
    W = kernel_matrix(tau)
    scores = []
    for h in hs:
        s = 0.0
        for a, b in ((f1, f2), (f2, f1)):
            i = select_smooth(a, h)
            s += W[i] @ b
        scores.append(s / 2)
    h_star = hs[int(np.argmax(scores))]
    return select_smooth((f1 + f2) / 2, h_star), h_star, scores


METHODS = {
    "直接取最大": lambda f1, f2: select_raw((f1 + f2) / 2),
    "平滑 h=0.01": lambda f1, f2: select_smooth((f1 + f2) / 2, 0.01),
    "平滑 h=0.02": lambda f1, f2: select_smooth((f1 + f2) / 2, 0.02),
    "平滑 h=0.04": lambda f1, f2: select_smooth((f1 + f2) / 2, 0.04),
    "平滑 h=0.08": lambda f1, f2: select_smooth((f1 + f2) / 2, 0.08),
    "平滑 h=0.16": lambda f1, f2: select_smooth((f1 + f2) / 2, 0.16),
    "邻域均值 − 1·标准差（r=0.03）": lambda f1, f2: select_mean_sd((f1 + f2) / 2, 0.03, 1.0),
    "邻域最坏值（r=0.02）": lambda f1, f2: select_worst((f1 + f2) / 2, 0.02),
    "GP 后验均值": lambda f1, f2: select_gp((f1 + f2) / 2, 0.0),
    "GP 后验均值（长度尺度 ≥ τ）": lambda f1, f2: select_gp((f1 + f2) / 2, 0.0, ells=(0.02, 0.04, 0.08, 0.16)),
    "GP 后验均值再按 τ 平滑": lambda f1, f2: int(np.argmax(smooth(gp_fit(THETA, (f1 + f2) / 2)[0], 0.02))),
    "嵌套验证选 h": lambda f1, f2: select_nested(f1, f2, (0.005, 0.01, 0.02, 0.04, 0.08, 0.16), 0.02)[0],
}


def evaluate(methods=None, reps=300, sigma=0.08, tau=0.02, spike=True, seed0=0):
    methods = methods or METHODS
    regret = {k: [] for k in methods}
    on_spike = {k: [] for k in methods}
    for r in range(reps):
        g, R, params = landscape(seed0 + r, tau, spike)
        f1, f2 = observe(g, sigma, 10_000 + seed0 + r)
        for k, m in methods.items():
            i = m(f1, f2)
            regret[k].append(R.max() - R[i])
            if spike:
                cs, ws, _ = params[2]
                on_spike[k].append(abs(THETA[i] - cs) < 3 * ws)
    out = []
    for k in methods:
        a = np.array(regret[k])
        out.append((k, a.mean(), a.std(ddof=1) / np.sqrt(len(a)), np.mean(on_spike[k]) if spike else float("nan")))
    return out


def h_vs_tau(taus=(0.005, 0.02, 0.05), hs=(0.005, 0.01, 0.02, 0.04, 0.08, 0.16), reps=200, sigma=0.08):
    """漂移的大小 τ 不同时，各个固定带宽 h 和“嵌套验证选 h”的平均稳健遗憾，以及嵌套验证选出的 h 的分布。"""
    out = {}
    for tau in taus:
        reg = np.zeros(len(hs))
        nested, picked = [], []
        for r in range(reps):
            g, R, _ = landscape(r, tau)
            f1, f2 = observe(g, sigma, 10_000 + r)
            f = (f1 + f2) / 2
            for j, h in enumerate(hs):
                reg[j] += R.max() - R[select_smooth(f, h)]
            i, h_star, _ = select_nested(f1, f2, hs, tau)
            nested.append(R.max() - R[i])
            picked.append(h_star)
        out[tau] = (reg / reps, float(np.mean(nested)), {h: picked.count(h) / reps for h in hs})
    return out


def noise_only(reps=300, sigma=0.15, seed0=500, h=0.02):
    """只有一个宽山包、没有尖峰，但评估噪声大。直接取最大：观测到的最大值比它的真实值高多少（乐观偏差）。"""
    rows = []
    for r in range(reps):
        g, R, _ = landscape(seed0 + r, 0.02, spike=False)
        f = (observe(g, sigma, 20_000 + r)[0])
        i_raw, i_s = select_raw(f), select_smooth(f, h)
        rows.append((f[i_raw] - g[i_raw], g.max() - g[i_raw], g.max() - g[i_s], smooth(f, h)[i_s] - g[i_s]))
    a = np.array(rows)
    return a.mean(0)


def adaptive_search(seed, budget=60, n_init=20, sigma=0.08, tau=0.02, replicate_every=4):
    """序贯搜索：先均匀随机评估 n_init 个点；之后每一步，用带宽 h_t = max(τ, 1.5·当前候选附近的平均间距)
    对已有的点做核平滑，取平滑分最高的点作候选；每 replicate_every 步对候选本身重复评估一次，其余步在候选附近
    按 N(候选, h_t²) 抽新点。返回最终选择、所有评估点、每一步的候选。"""
    g, R, params = landscape(seed, tau)
    rng = np.random.default_rng(seed + 777)
    xs = list(rng.uniform(0, 1, n_init))
    ys = [np.interp(x, THETA, g) + sigma * rng.standard_normal() for x in xs]
    cands = []

    def scores(h):
        X, Y = np.array(xs), np.array(ys)
        W = np.exp(-0.5 * ((THETA[:, None] - X[None, :]) / h) ** 2)
        dens = W.sum(1)
        S = (W @ Y) / np.maximum(dens, 1e-12)
        return np.where(dens > 1.0, S, -np.inf)       # 附近几乎没有点的地方不算

    h = 0.05
    for t in range(budget - n_init):
        S = scores(h)
        c = THETA[int(np.argmax(S))]
        near = np.sort(np.abs(np.array(xs) - c))[:6]
        h = max(tau, 1.5 * near.mean())
        cands.append((c, h))
        x = c if t % replicate_every == replicate_every - 1 else float(np.clip(rng.normal(c, h), 0, 1))
        xs.append(x)
        ys.append(np.interp(x, THETA, g) + sigma * rng.standard_normal())
    final = int(np.argmax(scores(h)))
    return final, np.array(xs), np.array(ys), cands, g, R, params


def random_search(seed, budget=60, sigma=0.08, tau=0.02):
    g, R, params = landscape(seed, tau)
    rng = np.random.default_rng(seed + 777)
    xs = rng.uniform(0, 1, budget)
    ys = np.interp(xs, THETA, g) + sigma * rng.standard_normal(budget)
    return int(np.argmin(np.abs(THETA - xs[np.argmax(ys)]))), R


def compare_search(reps=200, budget=60):
    out = {"随机搜索 + 直接取最大": [], "自适应（平滑 + 局部加密 + 重复评估）": []}
    for s in range(reps):
        i, R = random_search(3000 + s, budget)
        out["随机搜索 + 直接取最大"].append(R.max() - R[i])
        j, xs, ys, cands, g, R2, _ = adaptive_search(3000 + s, budget)
        out["自适应（平滑 + 局部加密 + 重复评估）"].append(R2.max() - R2[j])
    return {k: (np.mean(v), np.std(v, ddof=1) / np.sqrt(len(v))) for k, v in out.items()}



def estimate_tau(tau, K=8, reps=150, sigma=0.08, h=0.02, seed0=700):
    """走步验证估计 τ：K 个时期，每个时期的真实地形是同一个山包整体平移 δ_k ~ N(0, τ²)，各自加噪声观测、各自平滑选最优，
    τ̂ = 这 K 个最优位置的标准差。返回 τ̂ 的平均，以及 τ = 0 时（只有评估噪声）同样算出来的“噪声底”。"""
    est, floor = [], []
    for r in range(reps):
        rng = np.random.default_rng(seed0 + r)
        c, w, a = rng.uniform(0.3, 0.7), rng.uniform(0.03, 0.08), rng.uniform(0.8, 1.0)
        for t, store in ((tau, est), (0.0, floor)):
            picks = []
            for k in range(K):
                d = rng.normal(0, t)
                f = bump(THETA, c + d, w, a) + sigma * rng.standard_normal(len(THETA))
                picks.append(THETA[select_smooth(f, h)])
            store.append(np.std(picks, ddof=1))
    est, floor = np.array(est), np.array(floor)
    corrected = np.sqrt(np.maximum(np.mean(est ** 2) - np.mean(floor ** 2), 0))
    return float(np.sqrt(np.mean(est ** 2))), float(np.sqrt(np.mean(floor ** 2))), float(corrected)


G2 = 101
TH2 = np.linspace(0.0, 1.0, G2)


def _k1(h):
    d = TH2[:, None] - TH2[None, :]
    W = np.exp(-0.5 * (d / h) ** 2)
    return W / W.sum(1, keepdims=True)


def two_dim(reps=150, sigma=0.08, tau=(0.02, 0.06), seed0=900):
    """两个超参数：一个高原（宽 0.1）加一个更高的尖峰（宽约 0.01），各自在两个方向上的漂移是 τ = (τ₁, τ₂)。
    比较：直接取最大、两个方向都按各自的 τ 平滑（乘积核）、两个方向用同一个带宽 0.02。返回平均稳健遗憾。"""
    out = {"直接取最大": [], "乘积核，各方向用自己的 τ": [], "两个方向都用 0.02": []}
    X, Y = np.meshgrid(TH2, TH2, indexing="ij")
    for r in range(reps):
        rng = np.random.default_rng(seed0 + r)
        while True:
            cp, cs = rng.uniform(0.15, 0.85, 2), rng.uniform(0.15, 0.85, 2)
            if np.hypot(*(cp - cs)) > 0.3:
                break
        comps = [(cp, 0.1, rng.uniform(0.8, 0.95)), (cs, rng.uniform(0.008, 0.012), rng.uniform(1.05, 1.3))]
        g = sum(a * np.exp(-0.5 * (((X - c[0]) / w) ** 2 + ((Y - c[1]) / w) ** 2)) for c, w, a in comps)
        Rv = 0
        for c, w, a in comps:
            s1, s2 = np.hypot(w, tau[0]), np.hypot(w, tau[1])
            Rv = Rv + a * (w / s1) * (w / s2) * np.exp(-0.5 * (((X - c[0]) / s1) ** 2 + ((Y - c[1]) / s2) ** 2))
        F = g + sigma * rng.standard_normal(g.shape)
        picks = {
            "直接取最大": F,
            "乘积核，各方向用自己的 τ": _k1(tau[0]) @ F @ _k1(tau[1]).T,
            "两个方向都用 0.02": _k1(0.02) @ F @ _k1(0.02).T,
        }
        for k, S in picks.items():
            out[k].append(Rv.max() - Rv.flat[int(np.argmax(S))])
    return {k: (float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v)))) for k, v in out.items()}

if __name__ == "__main__":
    import time
    t = time.time()
    for row in evaluate(reps=200):
        print(row)
    print(time.time() - t)
    print(noise_only(200))
    print(compare_search(100))
    print(time.time() - t)
