"""第 86 题：已有的特征有很长的历史，新来一个只有很短历史的特征，怎么加进模型；
加进去以后"最近的表现"没有变好，怎么办。

模拟（股票的横截面面板）：N 只股票、TT 天。第 t 天第 i 只股票：
  老特征 X1..X10 ~ N(0,1)，从第 0 天就有
  新特征 Z = RHO·X1 + √(1−RHO²)·V，和 X1 相关；只有 t ≥ T_NEW 才看得到（之前是缺失）
  第二天的收益 y = BETA·X + GAMMA·Z + ε，ε ~ N(0,1)
训练期是前 T_TRAIN 天（新特征只在最后 T_TRAIN − T_NEW 天有），之后的天用来检验。

  make_panel()         生成数据
  ols(X, y)            带截距的最小二乘
  fit_old / fit_overlap_only / fit_residual / fit_impute_indicator   四种做法
  evaluate(...)        检验期里每天的横截面 IC（相关系数）取平均，以及合并的 R²
  recent_improvement_distribution(...)   新特征真的有用时，"最近 W 天的改善"有多大可能看起来 ≤ 0
随机数用 splitmix64 + Box–Muller，和 C++ 版本相同。
"""
import numpy as np

N = 100                         # 股票数
K = 10                          # 老特征的个数
T_TRAIN = 2000                  # 训练期天数
T_NEW = 1940                    # 新特征从第几天开始有（训练期里只有最后 60 天）
T_TEST = 250                    # 检验期天数
BETA = 0.03 * 0.8 ** np.arange(K)   # 老特征的系数：0.03、0.024、0.019……
GAMMA = 0.04                    # 新特征的系数
RHO = 0.7                       # 新特征和 X1 的相关系数

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)


def normals(seed, n):
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, 2 * n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        z = z ^ (z >> np.uint64(31))
    u1 = ((z[0::2] >> np.uint64(11)).astype(np.float64) + 1.0) * 2.0 ** -53
    u2 = (z[1::2] >> np.uint64(11)).astype(np.float64) * 2.0 ** -53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def make_panel(seed=1, n=N, days=T_TRAIN + T_TEST, beta=BETA, gamma=GAMMA, rho=RHO):
    """返回 dict：X（行×K）、Z（行）、y（行）、t（第几天）、i（第几只股票）。行的顺序：先按天、再按股票。"""
    rows = n * days
    k = len(beta)
    z = normals(seed, (k + 2) * rows).reshape(rows, k + 2)  # 每行 K + 2 个随机数：X1..XK、V、ε
    X = z[:, :k]
    Z = rho * X[:, 0] + np.sqrt(1 - rho * rho) * z[:, k]
    y = X @ beta + gamma * Z + z[:, k + 1]
    t = np.repeat(np.arange(days), n)
    i = np.tile(np.arange(n), days)
    return {"X": X, "Z": Z, "y": y, "t": t, "i": i}


def ols(A, y):
    """带截距的最小二乘，返回 (截距, 系数)。"""
    D = np.column_stack([np.ones(len(y)), A])
    b = np.linalg.lstsq(D, y, rcond=None)[0]
    return b[0], b[1:]


def fit_old(p, train_end=T_TRAIN):
    """只用老特征、全部训练期（2000 天）。"""
    m = p["t"] < train_end
    a, b = ols(p["X"][m], p["y"][m])
    return lambda X, Z: a + X @ b


def fit_overlap_only(p, t_new=T_NEW, train_end=T_TRAIN):
    """只用新特征有值的那 60 天，所有特征一起回归——老特征的系数也只用了 60 天。"""
    m = (p["t"] >= t_new) & (p["t"] < train_end)
    a, b = ols(np.column_stack([p["X"][m], p["Z"][m]]), p["y"][m])
    return lambda X, Z: a + X @ b[:-1] + Z * b[-1]


def fit_residual(p, t_new=T_NEW, train_end=T_TRAIN, shrink=0.0):
    """两步：(1) 老模型用全部 2000 天；(2) 在重叠的 60 天里，把新特征对老特征回归取残差 Z⊥（只保留新信息），
    再把老模型的残差对 Z⊥ 回归，得到新特征的增量系数 γ。shrink > 0 时把 γ 向 0 收缩（岭回归）。"""
    full = p["t"] < train_end
    a0, b0 = ols(p["X"][full], p["y"][full])
    m = (p["t"] >= t_new) & (p["t"] < train_end)
    c, d = ols(p["X"][m], p["Z"][m])                       # Z ≈ c + X·d
    zp = p["Z"][m] - c - p["X"][m] @ d                      # Z⊥：Z 里老特征解释不了的部分
    res = p["y"][m] - a0 - p["X"][m] @ b0                   # 老模型没解释的部分
    g = float(zp @ res / (zp @ zp + shrink))                # 一元回归（过原点，两者均值都≈0）
    return (lambda X, Z: a0 + X @ b0 + g * (Z - c - X @ d)), g


def fit_impute_indicator(p, t_new=T_NEW, train_end=T_TRAIN):
    """缺失的新特征填 0，再加一个"是否缺失"的 0/1 列，全部 2000 天一起回归。"""
    m = p["t"] < train_end
    miss = (p["t"][m] < t_new).astype(float)
    Zf = np.where(miss == 1, 0.0, p["Z"][m])
    a, b = ols(np.column_stack([p["X"][m], Zf, miss]), p["y"][m])
    k = p["X"].shape[1]
    return lambda X, Z: a + X @ b[:k] + Z * b[k]            # 检验期没有缺失：指示列是 0


def impute_coefs(p, t_new=T_NEW, train_end=T_TRAIN):
    """"填 0 + 指示列"估出来的 X1 系数和 Z 系数，以及理论上会偏到哪里：
    缺失的 1940 天里，最好的 X1 系数是 β1 + γρ（X1 替 Z 说话）；X1 的系数被这些天主导，
    于是在重叠的 60 天里，Z 只能解释 X1 剩下的部分，系数被压成 γ(1 − ρ²)。"""
    m = p["t"] < train_end
    miss = (p["t"][m] < t_new).astype(float)
    Zf = np.where(miss == 1, 0.0, p["Z"][m])
    a, b = ols(np.column_stack([p["X"][m], Zf, miss]), p["y"][m])
    k = p["X"].shape[1]
    return {"X1 系数": (float(b[0]), BETA[0] + GAMMA * RHO, BETA[0]), "Z 系数": (float(b[k]), GAMMA * (1 - RHO ** 2), GAMMA)}


def daily_ic(pred, y, t):
    """每天在横截面上算一次相关系数，返回每天的 IC 数组。"""
    days = np.unique(t)
    out = np.empty(len(days))
    for k, d in enumerate(days):
        m = t == d
        out[k] = np.corrcoef(pred[m], y[m])[0, 1]
    return out


def evaluate(p, model, start=T_TRAIN, end=T_TRAIN + T_TEST):
    m = (p["t"] >= start) & (p["t"] < end)
    pred = model(p["X"][m], p["Z"][m])
    y = p["y"][m]
    ic = daily_ic(pred, y, p["t"][m])
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    return float(ic.mean()), float(ic.std(ddof=1) / np.sqrt(len(ic))), float(r2), ic


def all_methods(p):
    true = lambda X, Z: X @ BETA + GAMMA * Z
    res_model, g = fit_residual(p)
    models = {"只用老特征（2000 天）": fit_old(p), "只用重叠的 60 天、全部一起回归": fit_overlap_only(p),
              "两步：老模型 + 新特征的增量（残差回归）": res_model, "缺失填 0 + 缺失指示列（2000 天）": fit_impute_indicator(p),
              "（参照）真实参数": true}
    return {k: evaluate(p, m) for k, m in models.items()}, g


def row_corr(a, b):
    """a、b 形状都是 (天数, 股票数)：每一行（每一天）算一次横截面相关系数。"""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def recent_improvement(n_rep=400, W=60, seed=11):
    """新特征真的有用（γ = GAMMA）。模拟 n_rep 段互相独立的"最近 W 天"，在每一段上比较
    新模型（老特征 + 新特征，真实参数）和老模型（没有新特征时最好的老模型）的平均 IC 之差。
    返回：每一段的平均差（n_rep 个），以及所有天"每天 IC 之差"的标准差。
    差 ≤ 0 的比例 = "新特征明明有用，最近 W 天看起来却没有变好"的概率。"""
    rng = np.random.default_rng(seed)
    e1 = np.zeros(K)
    e1[0] = 1.0
    diffs, daily = np.empty(n_rep), []
    for r in range(n_rep):
        X = rng.standard_normal((W, N, K))
        Z = RHO * X[..., 0] + np.sqrt(1 - RHO ** 2) * rng.standard_normal((W, N))
        y = X @ BETA + GAMMA * Z + rng.standard_normal((W, N))
        old = X @ (BETA + GAMMA * RHO * e1)                 # 没有 Z 时最好的老模型：X1 吸收了 Z 里和它相关的部分
        new = X @ BETA + GAMMA * Z
        d = row_corr(new, y) - row_corr(old, y)            # 每天 IC 之差（配对：同一天、同一批股票）
        diffs[r] = d.mean()
        daily.append(d)
    return diffs, float(np.concatenate(daily).std(ddof=1))



def overlap_mc(lengths=(20, 60, 250), seeds=range(1, 21), tau=0.03):
    """拓展：重叠期长短不同时，几种做法在检验期比"只用老特征"多出的平均 IC（对 seeds 个独立的面板取平均）。
    收缩版：给 γ 一个均值 0、标准差 tau 的正态先验，后验均值等价于岭回归，λ = 噪声方差 / tau²（噪声方差是 1）。"""
    lam = 1.0 / tau ** 2
    out = {L: {"全部重估": [], "两步法": [], "两步法 + 收缩": []} for L in lengths}
    for sd in seeds:
        p = make_panel(seed=sd)
        base = evaluate(p, fit_old(p))[0]
        for L in lengths:
            tn = T_TRAIN - L
            out[L]["全部重估"].append(evaluate(p, fit_overlap_only(p, t_new=tn))[0] - base)
            out[L]["两步法"].append(evaluate(p, fit_residual(p, t_new=tn)[0])[0] - base)
            out[L]["两步法 + 收缩"].append(evaluate(p, fit_residual(p, t_new=tn, shrink=lam)[0])[0] - base)
    return {L: {k: (float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v)))) for k, v in d.items()} for L, d in out.items()}

def days_needed(mean_diff, sd_daily_diff, z_alpha=1.96, z_beta=0.84):
    """配对比较：每天的 IC 之差均值 μ、标准差 σ，要以 80% 的把握在 5% 水平上看出改善，需要 ((z_α + z_β)·σ/μ)² 天。"""
    return ((z_alpha + z_beta) * sd_daily_diff / mean_diff) ** 2


if __name__ == "__main__":
    p = make_panel()
    print("前 3 行：", p["X"][:3].round(3), p["Z"][:3].round(3), p["y"][:3].round(3))
    res, g = all_methods(p)
    print("两步法估计的新特征增量系数 γ⊥ =", round(g, 4), " 真实值 =", GAMMA)
    for k, (ic, se, r2, _) in res.items():
        print(f"  {k}: IC {ic:.4f} ± {se:.4f}   R² {r2:.5f}")
    for W in (20, 60, 250):
        d, sd = recent_improvement(W=W)
        print(f"最近 {W} 天的改善：均值 {d.mean():.4f}  标准差 {d.std():.4f}  ≤ 0 的比例 {(d <= 0).mean():.3f}  每天差的标准差 {sd:.4f}")
    print("80% 把握需要的天数：", round(days_needed(d.mean(), sd)))
