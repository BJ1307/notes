"""第 54 题：OLS 的假设——每条假设管什么，违反了会怎样（蒙特卡洛），怎么发现，怎么补救。

随机数用 splitmix64 + Box–Muller，和 C++ 版本逐位相同。每个场景重复 REPS 次：
生成一份数据 → 做 OLS → 记下斜率估计、普通标准误、稳健标准误 → 看 95% 区间有没有盖住真值。

场景（关心的都是 x 的系数）：
  baseline    所有假设都成立
  hetero      误差的标准差随 |x| 变大（异方差）
  autocorr    x 和误差都是 AR(1) 时间序列（自相关）
  omitted     漏掉一个和 x 相关的变量 z（遗漏变量 → 有偏）
  measure     x 有测量误差（衰减偏差）
  collinear   两个自变量相关系数 0.98（多重共线性：无偏，但方差很大）
  small_norm  n = 10，正态误差（t 区间精确）
  small_skew  n = 10，偏斜的指数分布误差（正态性不成立）
  nonlinear   真实关系是 y = exp(x)，硬用直线拟合
  stambaugh   预测回归：x 很持续，x 的新息和收益的误差强负相关（真实系数 0，小样本有偏）
"""
from math import erf, exp, sqrt

import numpy as np

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)
TWO53 = 2.0 ** -53

REPS = 4000
# t 分布的 97.5% 分位数（自由度 = n − 系数个数）。用 scipy.stats.t.ppf(0.975, df) 算的，C++ 里写成同样的常数
T975 = {98: 1.9844674545084815, 97: 1.9847231860139845, 8: 2.306004135204166, 58: 2.0017174841452356}


def splitmix64(seed, n):
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        return z ^ (z >> np.uint64(31))


def normals(seed, n):
    """n 个标准正态数：每两个 64 位随机数用 Box–Muller 变出一个。"""
    o = splitmix64(seed, 2 * n)
    u1 = ((o[0::2] >> np.uint64(11)).astype(np.float64) + 1.0) * TWO53
    u2 = (o[1::2] >> np.uint64(11)).astype(np.float64) * TWO53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def uniforms(seed, n):
    """n 个 (0, 1] 上的均匀分布数。"""
    return ((splitmix64(seed, n) >> np.uint64(11)).astype(np.float64) + 1.0) * TWO53


def ar1(e, phi):
    """把每一行的新息 e[r, t] 变成平稳 AR(1)：第一个点从平稳分布出发，之后 x_t = φ·x_{t−1} + e_t。"""
    x = np.empty_like(e)
    x[:, 0] = e[:, 0] / sqrt(1 - phi * phi)
    for t in range(1, e.shape[1]):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    return x


# ---------- OLS：一次做 REPS 个回归（批量矩阵运算） ----------

def ols_batch(X, y, nw_lag=0):
    """X: (R, n, k)，y: (R, n)。返回 β̂ (R, k)、普通方差矩阵、White 方差矩阵、Newey–West 方差矩阵（都是 (R, k, k)）。

    β̂ = (XᵀX)⁻¹ Xᵀy
    普通：   s²(XᵀX)⁻¹，s² = 残差平方和 / (n − k)
    White：  (XᵀX)⁻¹ (Σ e_i² x_i x_iᵀ) (XᵀX)⁻¹           允许每个点的误差方差不同
    NW：     中间再加 Σ_ℓ w_ℓ Σ_t e_t e_{t−ℓ}(x_t x_{t−ℓ}ᵀ + x_{t−ℓ} x_tᵀ)，w_ℓ = 1 − ℓ/(L+1)   还允许相邻误差相关
    """
    R, n, k = X.shape
    XtX = np.einsum("rni,rnj->rij", X, X)
    inv = np.linalg.inv(XtX)
    b = np.einsum("rij,rj->ri", inv, np.einsum("rni,rn->ri", X, y))
    e = y - np.einsum("rni,ri->rn", X, b)
    s2 = (e * e).sum(axis=1) / (n - k)
    v_cls = inv * s2[:, None, None]
    u = X * e[:, :, None]                                   # u_t = x_t · e_t
    meat = np.einsum("rni,rnj->rij", u, u)
    v_white = inv @ meat @ inv
    for ell in range(1, nw_lag + 1):
        g = np.einsum("rni,rnj->rij", u[:, ell:], u[:, :-ell])
        meat = meat + (1 - ell / (nw_lag + 1)) * (g + np.transpose(g, (0, 2, 1)))
    v_nw = inv @ meat @ inv
    return b, v_cls, v_white, v_nw, e


def with_const(*cols):
    """把若干个 (R, n) 的自变量和一列常数 1 拼成 (R, n, k)。"""
    return np.stack([np.ones_like(cols[0])] + list(cols), axis=2)


# ---------- 场景 ----------

def make(name, reps=REPS):
    """生成一个场景的数据。返回 (X, y, 关心的系数位置, 真值, 稳健标准误用哪种, NW 滞后阶数, 说明)。"""
    if name == "baseline":
        n = 100; z = normals(101, reps * n * 2).reshape(reps, n, 2)
        x, eps = z[..., 0], z[..., 1]
        return with_const(x), 1 + 2 * x + eps, 1, 2.0, "white", 0, n
    if name == "hetero":
        n = 100; z = normals(102, reps * n * 2).reshape(reps, n, 2)
        x = z[..., 0]
        eps = z[..., 1] * (0.3 + 1.2 * np.abs(x))           # |x| 越大，误差越大
        return with_const(x), 1 + 2 * x + eps, 1, 2.0, "white", 0, n
    if name == "autocorr":
        n = 100; z = normals(103, reps * n * 2).reshape(reps, n, 2)
        x = ar1(z[..., 0] * sqrt(1 - 0.8 ** 2), 0.8)         # 平稳方差为 1 的 AR(1)
        eps = ar1(z[..., 1] * sqrt(1 - 0.8 ** 2), 0.8)
        return with_const(x), 1 + 2 * x + eps, 1, 2.0, "nw", 8, n
    if name == "omitted":
        n = 100; z = normals(104, reps * n * 3).reshape(reps, n, 3)
        x = z[..., 0]
        w = 0.6 * x + 0.8 * z[..., 1]                       # 漏掉的变量：和 x 的相关系数 0.6
        y = 1 + 2 * x + 1.5 * w + z[..., 2]
        return with_const(x), y, 1, 2.0, "white", 0, n
    if name == "measure":
        n = 100; z = normals(105, reps * n * 3).reshape(reps, n, 3)
        x_true = z[..., 0]
        y = 1 + 2 * x_true + z[..., 1]
        x_obs = x_true + 0.5 * z[..., 2]                    # 观测到的 x = 真 x + 噪声（方差 0.25）
        return with_const(x_obs), y, 1, 2.0, "white", 0, n
    if name == "collinear":
        n = 100; z = normals(106, reps * n * 3).reshape(reps, n, 3)
        x1 = z[..., 0]
        x2 = 0.98 * x1 + sqrt(1 - 0.98 ** 2) * z[..., 1]
        y = 1 + 2 * x1 + 1 * x2 + z[..., 2]
        return with_const(x1, x2), y, 1, 2.0, "white", 0, n
    if name == "small_norm":
        n = 10; z = normals(107, reps * n * 2).reshape(reps, n, 2)
        x, eps = z[..., 0], z[..., 1]
        return with_const(x), 1 + 2 * x + eps, 1, 2.0, "white", 0, n
    if name == "small_skew":
        n = 10; x = normals(108, reps * n).reshape(reps, n)
        eps = -np.log(uniforms(109, reps * n).reshape(reps, n)) - 1.0   # 指数分布减去均值：均值 0、方差 1、很偏
        return with_const(x), 1 + 2 * x + eps, 1, 2.0, "white", 0, n
    if name == "nonlinear":
        n = 100; z = normals(110, reps * n * 2).reshape(reps, n, 2)
        x = z[..., 0]
        y = np.exp(x) + 0.5 * z[..., 1]
        # "真值"取最优线性近似的斜率：Cov(x, eˣ)/Var(x) = E[eˣ] = e^{1/2}（Stein 引理）
        return with_const(x), y, 1, exp(0.5), "white", 0, n
    if name == "stambaugh":
        n = 60; z = normals(111, reps * (n + 1) * 2).reshape(reps, n + 1, 2)
        v = z[..., 0]
        u = -0.9 * v + sqrt(1 - 0.81) * z[..., 1]           # 收益的误差和 x 的新息相关 −0.9
        xs = ar1(v * sqrt(1 - 0.95 ** 2), 0.95)             # 很持续的预测变量（比如股息率），平稳方差 1
        r_next = u[:, 1:]                                   # 真实系数 0：r_{t+1} = u_{t+1}
        return with_const(xs[:, :-1]), r_next, 1, 0.0, "white", 0, n
    raise ValueError(name)


SCENARIOS = ["baseline", "hetero", "autocorr", "omitted", "measure", "collinear", "small_norm", "small_skew", "nonlinear", "stambaugh"]


def run(name, reps=REPS):
    """一个场景的汇总：β̂ 的平均、偏差、真实标准差，普通/稳健标准误的平均，两种 95% 区间的覆盖率。"""
    X, y, j, truth, kind, lag, n = make(name, reps)
    b, v_cls, v_white, v_nw, _ = ols_batch(X, y, nw_lag=lag)
    k = X.shape[2]
    crit = T975[n - k]
    bj = b[:, j]
    se_c = np.sqrt(v_cls[:, j, j])
    se_r = np.sqrt((v_nw if kind == "nw" else v_white)[:, j, j])
    cov_c = float(np.mean(np.abs(bj - truth) <= crit * se_c))
    cov_r = float(np.mean(np.abs(bj - truth) <= crit * se_r))
    return dict(name=name, n=n, truth=truth, mean=float(bj.mean()), bias=float(bj.mean() - truth),
                sd=float(bj.std(ddof=1)), se_cls=float(se_c.mean()), se_rob=float(se_r.mean()),
                cov_cls=cov_c, cov_rob=cov_r, robust=kind)


# ---------- 公式：遗漏变量偏差、衰减偏差、VIF、Stambaugh 偏差 ----------

def ovb_formula(beta_z=1.5, cov_xz=0.6, var_x=1.0):
    """漏掉 z 时 x 系数的极限：β_x + β_z·Cov(x, z)/Var(x)。"""
    return 2.0 + beta_z * cov_xz / var_x


def attenuation(var_x=1.0, var_u=0.25):
    """测量误差：β̂ → β·Var(x)/(Var(x) + Var(u))。"""
    return 2.0 * var_x / (var_x + var_u)


def vif(rho=0.98):
    return 1 / (1 - rho * rho)


def stambaugh_bias(rho=0.95, n=60, corr_uv=-0.9):
    """Stambaugh (1999) 的近似：E[β̂ − β] ≈ (σ_uv/σ_v²)·E[ρ̂ − ρ]，E[ρ̂ − ρ] ≈ −(1 + 3ρ)/n。

    本场景里 x 的平稳方差是 1，新息 v 的方差是 1 − ρ²，u 的方差是 1，Cov(u, v) = corr·√(1−ρ²)。
    """
    sv2 = 1 - rho * rho
    suv = corr_uv * sqrt(sv2)
    return (suv / sv2) * (-(1 + 3 * rho) / n)


# ---------- 诊断：每个场景取前 500 份数据，看检验统计量平均是多少、检验拒绝的比例 ----------

def diagnostics(name, reps=500):
    """残差诊断（只用单个自变量的场景）：
    White 检验：e² 对 [1, x, x²] 回归，n·R² 在同方差下近似 χ²(2)，大于 5.991 就拒绝"同方差"；
    Durbin–Watson：Σ(e_t − e_{t−1})² / Σe_t² ≈ 2(1 − 残差的一阶自相关)，接近 2 说明没有自相关；
    残差偏度：正态分布是 0；
    VIF：两个自变量时 1/(1 − r²)。
    """
    X, y, j, truth, kind, lag, n = make(name, reps)
    b, *_, e = ols_batch(X, y)
    e2 = e * e
    if X.shape[2] == 2:
        x = X[:, :, 1]
        A = with_const(x, x * x)
        g, *_ = ols_batch(A, e2)
        fit = np.einsum("rni,ri->rn", A, g)
        r2 = 1 - ((e2 - fit) ** 2).sum(axis=1) / ((e2 - e2.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
        white_rej = float(np.mean(n * r2 > 5.991464547107979))       # χ²(2) 的 95% 分位数
        v = 1.0
    else:
        white_rej = float("nan")
        r = np.array([np.corrcoef(X[i, :, 1], X[i, :, 2])[0, 1] for i in range(reps)])
        v = float(np.mean(1 / (1 - r * r)))
    dw = float(np.mean(((e[:, 1:] - e[:, :-1]) ** 2).sum(axis=1) / e2.sum(axis=1)))
    ec = e - e.mean(axis=1, keepdims=True)
    skew = float(np.mean((ec ** 3).mean(axis=1) / (ec ** 2).mean(axis=1) ** 1.5))
    return dict(name=name, white_rej=white_rej, dw=dw, skew=skew, vif=v)


def residual_samples():
    """画残差图用：几个场景的第一份数据 (x, 拟合值, 残差)。"""
    out = {}
    for name in ["baseline", "hetero", "nonlinear", "autocorr"]:
        X, y, *_ = make(name, reps=101)
        b, *_, e = ols_batch(X, y)
        # 取一份"典型"的：Durbin–Watson 统计量等于这 101 份的中位数的那一份（第一份可能碰巧不典型）
        dw = ((e[:, 1:] - e[:, :-1]) ** 2).sum(axis=1) / (e * e).sum(axis=1)
        i = int(np.argsort(dw)[50]) if name == "autocorr" else 0
        out[name] = (X[i, :, 1], X[i] @ b[i], e[i])
    return out


def phi(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


if __name__ == "__main__":
    for s in SCENARIOS:
        r = run(s)
        print(f"{s:11s} mean {r['mean']:.4f} bias {r['bias']:+.4f} sd {r['sd']:.4f} se_cls {r['se_cls']:.4f} "
              f"se_rob {r['se_rob']:.4f} cov_cls {r['cov_cls']:.4f} cov_rob {r['cov_rob']:.4f}")
    print(ovb_formula(), attenuation(), vif(), stambaugh_bias())
    for s in SCENARIOS:
        print(diagnostics(s))
